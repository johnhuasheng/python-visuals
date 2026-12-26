"""
花束玫瑰 (GPU 网格版)
=====================
依赖:  pip install numpy moderngl glfw opencv-python
运行:  python rose_bouquet.py                     实时窗口 (拖动旋转 / 滚轮缩放 / 空格暂停 / C 代码 / S 截图)
导出:  python rose_bouquet.py --save rose.mp4 --seconds 15
       python rose_bouquet.py --code --save rose_code.mp4           带代码编辑器

三束玫瑰立在镜面上:  香槟色 + 牛皮纸 | 正红色 + 黑金纸 | 粉色 + 珠光白纸
  * 每朵玫瑰 30 片花瓣, 按黄金角 (137.5°) 螺旋排列:
      里层花瓣直立、向内合拢 -> 花心是紧裹的漩涡
      外层花瓣向外张开, 瓣缘向后翻卷, 边缘有轻微波浪
  * 开场时每朵都是花苞, 依次 "绽放" —— 花瓣形状完全在显卡里实时计算
  * 天鹅绒花瓣光照: 包裹漫反射 + 透光 + 绒面边缘光
  * 花茎、三出复叶 (带锯齿和叶脉)、萼片、包装纸 (褶皱)、缎带蝴蝶结
  * 镜面倒影、飘落的花瓣、金色微光、背景散景
"""
import math

import numpy as np
import moderngl

import glfx

SPEED = 1.0
BLOOM_TIME = 4.0          # 一朵花从花苞到盛开的秒数
rng = np.random.default_rng(1314)

NU, NV = 26, 15           # 每片花瓣的网格精度
PETALS = 30               # 每朵花的花瓣数

# ------------------------------------------------------------------ 着色器
VS_HEAD = """
#version 330
uniform mat4 u_vp;
uniform vec3 u_eye;
uniform float u_time;
uniform float u_mirror;
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_alb;
out vec2 v_uv;
out float v_mat;
out float v_occ;
vec3 mirror(vec3 p) { return u_mirror > 0.5 ? vec3(p.x, -p.y, p.z) : p; }
mat3 frame(vec3 z) {
    z = normalize(z);
    vec3 x = normalize(cross(abs(z.y) < 0.95 ? vec3(0, 1, 0) : vec3(1, 0, 0), z));
    return mat3(x, cross(z, x), z);
}
"""

PETAL_FN = """
// 一片花瓣上 (u 瓣根->瓣尖, v 左->右) 的点, 局部坐标: z 为花轴
vec3 petal(float u, float v, float s, float phi, float o, float seed) {
    float L  = (0.30 + 0.80 * s) * mix(0.72, 1.0, o);
    float a0 = radians(mix(-4.0 + 10.0 * s, -14.0 + 42.0 * pow(s, 1.4), o));   // 瓣根张开角
    float a1 = radians(mix(4.0 + 8.0 * s, 8.0 + 58.0 * s * s * s, o));            // 越往瓣尖越向外弯
    float hw = radians(mix(98.0 - 30.0 * s, 95.0 - 33.0 * s, o));              // 花瓣包住的角度 (半宽)
    float rho = 0.02 + 0.10 * s * mix(0.4, 1.0, o), h = 0.0;
    const int N = 10;
    float du = u / float(N);
    for (int i = 0; i < N; i++) {
        float uu = (float(i) + 0.5) * du;
        float a = a0 + a1 * pow(uu, 1.6);
        rho += sin(a) * du * L;
        h   += cos(a) * du * L;
    }
    float f = pow(sin(1.5708 * min(u / 0.58, 1.0)), 0.75);                    // 瓣根窄, 上部宽而圆
    float th = phi + v * hw * f;
    float vv = v * v;
    float curl = 0.7 * pow(s, 1.4) * o * smoothstep(0.55, 1.0, u);                    // 瓣缘外翻
    rho += L * (0.24 * curl * (0.45 + vv) + 0.07 * o * s * pow(abs(v), 3.0) * u);
    h   -= L * (0.11 * curl * (0.4 + vv));
    h   *= 1.0 - 0.16 * vv * u;                                                // 瓣顶是圆弧
    rho += 0.012 * L * sin(v * 5.0 + seed * 7.0) * pow(u, 3.0);                // 边缘波浪
    return vec3(rho * cos(th), rho * sin(th), h);
}
"""

ROSE_VS = VS_HEAD + PETAL_FN + """
in vec2 a_uv;
in vec4 a_c;      // 花心位置, 大小
in vec4 a_ax;     // 花轴方向, 开花时刻
in vec4 a_pp;     // 黄金角 phi, 层 s (0 最里 1 最外), 种子, 明暗扰动
in vec3 a_col;
void main() {
    float u = a_uv.x, v = a_uv.y;
    float o = clamp((u_time - a_ax.w) / %(BT).1f, 0.0, 1.0);
    o = 0.70 * (1.0 - pow(1.0 - o, 3.0));                       // 缓出; 停在七分开 (最好看的状态)
    o *= 0.97 + 0.03 * sin(u_time * 0.7 + a_pp.z * 9.0);         // 盛开后轻轻 "呼吸"
    float s = a_pp.y;
    vec3 lp = petal(u, v, s, a_pp.x, o, a_pp.z);
    float uc = max(u, 0.04), e = 0.02;
    vec3 du = petal(uc + e, v, s, a_pp.x, o, a_pp.z) - petal(uc - e, v, s, a_pp.x, o, a_pp.z);
    vec3 dv = petal(uc, min(v + e, 1.0), s, a_pp.x, o, a_pp.z) - petal(uc, max(v - e, -1.0), s, a_pp.x, o, a_pp.z);
    mat3 R = frame(a_ax.xyz);
    vec3 p = a_c.xyz + R * lp * a_c.w;
    v_nrm = mirror(normalize(R * cross(du, dv)));
    v_pos = mirror(p);
    gl_Position = u_vp * vec4(v_pos, 1.0);
    // 颜色: 瓣根浅一点, 瓣缘略深/略亮, 每片有细微差别
    vec3 col = a_col * (0.92 + 0.16 * a_pp.w);
    col = mix(col * vec3(1.05, 1.15, 1.0) + 0.05, col, smoothstep(0.0, 0.25, u));
    col *= mix(1.0, 0.82, smoothstep(0.75, 1.0, u) * (1.0 - s * 0.5));
    v_alb = col;
    // 遮蔽: 花心深处暗, 内层瓣尖能接到光
    float occ = mix(0.22, 1.0, smoothstep(0.0, 0.8, s)) * mix(0.30, 1.0, smoothstep(0.0, 0.7, u));
    v_occ = max(occ, (1.0 - s) * u * u * 0.85);
    v_uv = a_uv;
    v_mat = 0.0;
}
""" % {"BT": BLOOM_TIME}

MESH_VS = VS_HEAD + """
in vec3 a_p;
in vec3 a_n;
in vec3 a_c;
in float a_m;
in vec2 a_t;
void main() {
    // 叶子 / 缎带尾巴随风轻摆
    vec3 p = a_p;
    if (a_m > 0.5 && a_m < 1.5) p += vec3(0.02, 0.012, 0.02) * sin(u_time * 1.3 + p.y * 1.7 + p.x) * a_t.x;
    v_pos = mirror(p);
    v_nrm = mirror(a_n);
    gl_Position = u_vp * vec4(v_pos, 1.0);
    v_alb = a_c;
    v_uv = a_t;
    v_mat = a_m;
    v_occ = 1.0;
}
"""

FALL_VS = VS_HEAD + PETAL_FN + """
in vec2 a_uv;
in vec4 a_s;      // 起点, 相位
in vec4 a_m;      // 周期, 翻滚速度, 大小, 颜色序号
uniform vec3 u_cols[3];
mat3 rot3(vec3 ax, float a) {
    ax = normalize(ax);
    float c = cos(a), s = sin(a), k = 1.0 - c;
    return mat3(c + ax.x * ax.x * k, ax.y * ax.x * k + ax.z * s, ax.z * ax.x * k - ax.y * s,
                ax.x * ax.y * k - ax.z * s, c + ax.y * ax.y * k, ax.z * ax.y * k + ax.x * s,
                ax.x * ax.z * k + ax.y * s, ax.y * ax.z * k - ax.x * s, c + ax.z * ax.z * k);
}
void main() {
    float u = a_uv.x, v = a_uv.y;
    float age = fract(u_time / a_m.x + a_s.w);
    float H = a_s.y;
    vec3 c = a_s.xyz + vec3(1.4 * sin(age * 6.0 + a_s.w * 9.0), -age * H, 1.2 * cos(age * 5.0 + a_s.w * 7.0));
    mat3 R = rot3(vec3(sin(a_s.w * 11.0), 0.7, cos(a_s.w * 7.0)), u_time * a_m.y + a_s.w * 20.0);
    float sc = a_m.z * smoothstep(0.0, 0.04, age) * (1.0 - smoothstep(0.93, 1.0, age));
    vec3 lp = petal(u, v, 0.8, 0.0, 0.55, a_s.w) - vec3(0.4, 0.0, 0.3);
    float uc = max(u, 0.04), e = 0.02;
    vec3 du = petal(uc + e, v, 0.8, 0.0, 0.55, a_s.w) - petal(uc - e, v, 0.8, 0.0, 0.55, a_s.w);
    vec3 dv = petal(uc, min(v + e, 1.0), 0.8, 0.0, 0.55, a_s.w) - petal(uc, max(v - e, -1.0), 0.8, 0.0, 0.55, a_s.w);
    v_pos = mirror(c + R * lp * sc);
    v_nrm = mirror(R * normalize(cross(du, dv)));
    gl_Position = u_vp * vec4(v_pos, 1.0);
    v_alb = u_cols[int(a_m.w + 0.5)];
    v_uv = a_uv;
    v_mat = 0.0;
    v_occ = 0.9;
}
"""

SHADE_FS = """
#version 330
uniform vec3 u_eye;
uniform vec3 u_key;
uniform vec3 u_rim;
uniform float u_mirror;
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_alb;
in vec2 v_uv;
in float v_mat;
in float v_occ;
out vec4 f;
float h12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float n2(vec2 x) {
    vec2 i = floor(x), g = fract(x);
    g = g * g * (3.0 - 2.0 * g);
    return mix(mix(h12(i), h12(i + vec2(1, 0)), g.x), mix(h12(i + vec2(0, 1)), h12(i + vec2(1, 1)), g.x), g.y);
}
void main() {
    vec3 V = normalize(u_eye - v_pos);
    vec3 N = dot(v_nrm, v_nrm) > 1e-10 ? normalize(v_nrm) : V;   // 退化的法线 (叶尖/叶根) 用视线代替
    if (dot(N, V) < 0.0) N = -N;                    // 双面
    vec3 K = u_key, Rm = u_rim;
    if (u_mirror > 0.5) { K.y = -K.y; Rm.y = -Rm.y; }
    vec3 keyC = vec3(1.0, 0.92, 0.82) * 2.2;
    vec3 rimC = vec3(0.70, 0.80, 1.0) * 2.0;
    vec3 amb  = vec3(0.07, 0.065, 0.08);
    float NV = max(dot(N, V), 0.0);
    float fres = pow(1.0 - NV, 3.0);
    vec3 H = normalize(K + V);
    float kd = dot(N, K);
    vec3 a = v_alb;
    int m = int(v_mat + 0.5);
    vec3 col;
    if (m == 0) {                                        // 天鹅绒花瓣
        float wrap = clamp((kd + 0.45) / 1.45, 0.0, 1.0);
        float trans = max(dot(-N, K), 0.0) * 0.55 + max(dot(-N, Rm), 0.0) * 0.45;
        vec3 sss = pow(a, vec3(0.8));
        col = a * (amb * 2.0 + keyC * wrap) * v_occ
            + sss * keyC * trans * 0.32 * v_occ
            + sqrt(a) * rimC * fres * 0.30 * v_occ
            + keyC * pow(max(dot(N, H), 0.0), 28.0) * 0.035 * v_occ;
    } else if (m == 1) {                                 // 叶子 / 花茎: 蜡质光泽
        float vein = 1.0 + 1.6 * exp(-pow((v_uv.y - 0.5) / 0.025, 2.0)) * step(0.01, v_uv.x)
                   + 0.35 * smoothstep(0.85, 1.0, sin((v_uv.x * 14.0 - abs(v_uv.y - 0.5) * 9.0) * 3.14159)) ;
        float wrap = clamp((kd + 0.3) / 1.3, 0.0, 1.0);
        col = a * vein * (amb * 2.0 + keyC * wrap) + keyC * pow(max(dot(N, H), 0.0), 60.0) * 0.18
            + a * rimC * fres * 0.6 + max(dot(-N, K), 0.0) * a * vec3(0.6, 1.0, 0.3) * 0.5;
    } else if (m == 2 || m == 5) {                       // 包装纸: 哑光 + 褶皱纹理
        float crin = 0.82 + 0.18 * n2(v_uv * vec2(60.0, 18.0)) + 0.1 * n2(v_uv * vec2(9.0, 3.0));
        float wrap = clamp((kd + 0.4) / 1.4, 0.0, 1.0);
        col = a * crin * (amb * 2.5 + keyC * wrap * 0.75) + rimC * fres * 0.04 + max(dot(-N, K), 0.0) * a * 0.25;
        if (m == 5 && v_uv.x > 0.965) {                  // 黑纸上的金边
            vec3 gold = vec3(1.0, 0.70, 0.30);
            col = gold * (0.1 + 0.8 * max(kd, 0.0)) + gold * keyC * pow(max(dot(N, H), 0.0), 40.0) * 0.8;
        }
    } else {                                             // 缎带: 丝光
        float wrap = clamp((kd + 0.3) / 1.3, 0.0, 1.0);
        float sheen = pow(max(dot(N, H), 0.0), 14.0);
        col = a * (amb * 2.0 + keyC * wrap * 0.8) + mix(vec3(1.0), a, 0.5) * keyC * sheen * 0.55 + a * rimC * fres * 0.5;
    }
    if (u_mirror > 0.5) col *= 0.20 * exp(v_pos.y * 0.22);       // 倒影: 暗、往下渐隐
    f = vec4(max(col, vec3(0.0)), 1.0);
    if (any(isnan(col))) f = vec4(0.0, 0.0, 0.0, 1.0);
}
"""

GLOW_VS = glfx.POINT_VS_HEADER + """
in vec4 a_p;      // xyz, w 种子
in vec4 a_c;      // rgb, w 大小
in float a_k;     // 0 金粉 (上升) 1 背景散景
void main() {
    vec3 p = a_p.xyz;
    float tw;
    if (a_k < 0.5) {
        p.y = mod(p.y + u_time * (0.25 + 0.3 * fract(a_p.w * 7.0)), 15.0);
        p.x += 0.5 * sin(u_time * 0.4 + a_p.w * 30.0);
        p.z += 0.5 * cos(u_time * 0.3 + a_p.w * 20.0);
        tw = pow(0.5 + 0.5 * sin(a_p.w * 80.0 + u_time * 2.3), 4.0) * sin(3.14159 * p.y / 15.0);
    } else if (a_k < 1.5) {
        tw = 0.6 + 0.4 * sin(a_p.w * 10.0 + u_time * 0.5);
    } else {
        tw = 0.8 + 0.2 * sin(a_p.w * 40.0 + u_time * 1.5);
        p += vec3(0.02, 0.01, 0.02) * sin(u_time * 1.3 + p.y * 1.7 + p.x);
    }
    emit(p, a_c.w, a_c.rgb * tw, min(a_k, 1.0) * step(a_k, 1.5));
}
"""


# ------------------------------------------------------------------ 网格工具
def nz(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


class Mesh:
    """收集三角网格: 每个顶点 = 位置3 法线3 颜色3 材质1 纹理坐标2"""

    def __init__(self):
        self.v, self.i, self.n = [], [], 0

    def grid(self, P, col, mat, uv=None):
        nu, nv, _ = P.shape
        N = nz(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
        if uv is None:
            uu, vv = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
            uv = np.stack([uu, vv], -1)
        C = np.broadcast_to(np.asarray(col, np.float32), P.shape)
        M = np.full(P.shape[:2] + (1,), float(mat))
        self.v.append(np.concatenate([P, N, C, M, uv], -1).reshape(-1, 12))
        k = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)[None, :]).ravel()
        self.i.append((np.stack([k, k + nv, k + 1, k + 1, k + nv, k + nv + 1], 1).ravel() + self.n).astype(np.uint32))
        self.n += nu * nv

    def tube(self, path, radius, col, mat=1, segs=10):
        T = nz(np.gradient(path, axis=0))
        ref = np.where(np.abs(T[:, 1:2]) < 0.9, [[0, 1, 0]], [[1, 0, 0]])
        A = nz(np.cross(T, ref))
        Bv = np.cross(T, A)
        a = np.linspace(0, 2 * np.pi, segs + 1)
        r = np.broadcast_to(radius, (len(path),))[:, None, None]
        P = path[:, None, :] + r * (np.cos(a)[None, :, None] * A[:, None, :] + np.sin(a)[None, :, None] * Bv[:, None, :])
        self.grid(P, col, mat)

    def arrays(self):
        return np.vstack(self.v).astype(np.float32), np.concatenate(self.i)


def bezier(p0, p1, p2, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def frame_np(z):
    z = z / np.linalg.norm(z)
    h = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = np.cross(h, z)
    x /= np.linalg.norm(x)
    return x, np.cross(z, x), z


def leaf(mesh, base, d, up, L, W, col, droop=0.35):
    """单片玫瑰小叶: 卵形, 锯齿边, 沿叶脉对折, 叶尖下垂"""
    d = d / np.linalg.norm(d)
    side = np.cross(d, up)
    side /= np.linalg.norm(side)
    n0 = np.cross(side, d)
    u = np.linspace(0, 1, 18)[:, None]
    v = np.linspace(-1, 1, 9)[None, :]
    saw = 1.0 - 0.10 * ((u * 11) % 1.0)
    w = W * np.sin(np.pi * np.clip(u, 0, 1) ** 0.8) ** 0.9 * saw
    x = v * w
    z = 0.30 * np.abs(x) - droop * u ** 2 * L
    P = base + (u * L)[..., None] * d + x[..., None] * side + z[..., None] * n0
    uv = np.stack(np.broadcast_arrays(u, (v + 1) / 2), -1)
    mesh.grid(P, col, 1, uv)


def leaf_group(mesh, at, out, col, size):
    """三出复叶: 一根叶柄 + 顶端一片 + 两侧各一片"""
    out = out / np.linalg.norm(out)
    up = np.array([0.0, 1.0, 0.0])
    tip = at + out * 0.55 * size + up * 0.1 * size
    mesh.tube(bezier(at, at + out * 0.3 * size + up * 0.12 * size, tip, 8), 0.025 * size, col * 0.8)
    leaf(mesh, tip, out + up * 0.15, up, 1.0 * size, 0.42 * size, col)
    side = np.cross(out, up)
    side /= np.linalg.norm(side)
    for sgn in (-1, 1):
        b = at + out * 0.35 * size + up * 0.08 * size
        leaf(mesh, b, out * 0.5 + side * sgn, up, 0.75 * size, 0.33 * size, col * 0.95)


# ------------------------------------------------------------------ 一束花
BUNCHES = [   # (玫瑰颜色, 包装纸颜色, 包装材质, 缎带颜色, 位置x, z, 倾斜, 开花延迟)
    ((0.60, 0.34, 0.21), (0.26, 0.15, 0.07), 2, (0.85, 0.80, 0.70), -7.6, 0.6, 0.14, 0.9),
    ((0.16, 0.0015, 0.006), (0.012, 0.012, 0.014), 5, (0.80, 0.50, 0.16), 0.0, -0.8, 0.0, 0.0),
    ((0.56, 0.12, 0.19), (0.40, 0.39, 0.38), 2, (0.92, 0.42, 0.52), 7.6, 0.6, -0.14, 1.6),
]


FILLER = []          # 满天星的位置 (世界坐标), 由 build_bunch 填入


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def build_bunch(mesh, rose_rows, bi, rose_col, paper_col, paper_mat, ribbon_col, bx, bz, tilt, delay):
    R = rot_z(tilt)
    T = np.array([bx, 4.6, bz])
    W = lambda p: p @ R.T + T                       # 局部 -> 世界
    Wd = lambda d: d @ R.T
    stem_c = np.array([0.022, 0.060, 0.016])
    leaf_c = np.array([0.016, 0.045, 0.014])
    cap = np.array([0.0, 4.0, 0.0])
    tie = np.zeros(3)
    m = Mesh()
    # 花头排布: 顶部一朵 + 一圈六朵 + 外圈四朵
    dirs = [np.array([0.0, 1.0, 0.0])]
    for k in range(6):
        a = k * math.pi / 3 + 0.3
        p = math.radians(36)
        dirs.append(np.array([math.sin(p) * math.cos(a), math.cos(p), math.sin(p) * math.sin(a)]))
    for k in range(4):
        a = k * math.pi / 2 + 0.9
        p = math.radians(66)
        dirs.append(np.array([math.sin(p) * math.cos(a), math.cos(p), math.sin(p) * math.sin(a)]))
    for j, d in enumerate(dirs):
        d = d + rng.normal(0, 0.04, 3)
        d /= np.linalg.norm(d)
        head = cap + d * 3.0
        axis = d * 0.8 + np.array([0, 0.45, 0])
        axis /= np.linalg.norm(axis)
        size = rng.uniform(1.25, 1.42) * (0.9 if j > 6 else 1.0)
        # 花茎: 花头 -> 绑扎点 -> 下方剪口
        low = np.array([rng.normal(0, 0.12), -4.4, rng.normal(0, 0.12)]) + np.r_[d[0], 0, d[2]] * 0.35
        p1 = head - axis * 0.25 * size
        path = np.vstack([bezier(p1, p1 - axis * 2.0, tie + rng.normal(0, 0.06, 3), 24), bezier(tie, tie * 0.5 + low * 0.5, low, 12)[1:]])
        m.tube(path, 0.07, stem_c)
        # 花托 + 萼片
        bulb = np.vstack([p1 + axis * 0.18 * size, p1 - axis * 0.25 * size])
        m.tube(np.linspace(bulb[0], bulb[1], 6), np.linspace(0.17, 0.08, 6) * size, stem_c * 1.2)
        fx, fy, fz = frame_np(axis)
        for k in range(5):
            a = k * 2 * math.pi / 5 + rng.uniform(0, 0.3)
            out = math.cos(a) * fx + math.sin(a) * fy
            leaf(m, p1 + axis * 0.1 * size, out * 0.9 - axis * 0.45, axis, 0.75 * size, 0.09 * size, leaf_c * 1.3, droop=0.5)
        # 叶子 (外圈的花才有, 从包装纸里伸出来)
        if False:                                   # (叶子统一放在花间填充层, 避免穿出包装纸)
            at = path[10]
            out = np.r_[d[0], 0.2, d[2]]
            leaf_group(m, at, out + rng.normal(0, 0.2, 3), leaf_c * rng.uniform(0.85, 1.15), rng.uniform(1.1, 1.4))
        # 花瓣实例数据 (世界坐标)
        center = W(head[None])[0]
        wax = Wd(axis[None])[0]
        t0 = delay + rng.uniform(0.0, 1.4)
        for i in range(PETALS):
            s = (i / (PETALS - 1)) ** 0.85
            phi = i * 2.399963 + rng.normal(0, 0.08)
            rose_rows.append([*center, size, *wax, t0, phi, s, rng.random(), rng.random(), *rose_col])
    # 花与花之间的填充: 一层叶子 + 满天星 (挡住下面的花茎)
    for k in range(60):
        pol, az = math.radians(rng.uniform(10, 72)), rng.uniform(0, 2 * math.pi)
        d = np.array([math.sin(pol) * math.cos(az), math.cos(pol), math.sin(pol) * math.sin(az)])
        at = cap + d * rng.uniform(1.6, 2.4)
        leaf_group(m, at, d + np.array([0, 0.3, 0]), leaf_c * rng.uniform(0.8, 1.2), rng.uniform(0.9, 1.3))
    for k in range(40):                              # 内层: 更低、更靠里, 挡住花茎
        pol, az = math.radians(rng.uniform(40, 80)), rng.uniform(0, 2 * math.pi)
        d = np.array([math.sin(pol) * math.cos(az), math.cos(pol), math.sin(pol) * math.sin(az)])
        leaf_group(m, cap + d * rng.uniform(0.6, 1.5), d + np.array([0, 0.5, 0]), leaf_c * rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.4))
    n = 900
    pol = np.radians(rng.uniform(5, 80, n))
    az = rng.uniform(0, 2 * np.pi, n)
    d = np.stack([np.sin(pol) * np.cos(az), np.cos(pol), np.sin(pol) * np.sin(az)], 1)
    FILLER.append(W(cap + d * rng.uniform(2.6, 3.4, (n, 1))))
    # 包装纸: 两层带褶皱的喇叭形纸, 各包住约 260°
    for layer, (a0, span, rmul, hmul) in enumerate(((0.2, 4.5, 1.0, 1.0), (2.9, 4.5, 1.06, 0.92))):
        th = np.linspace(a0, a0 + span, 90)[None, :]
        hh = np.linspace(0, 1, 26)[:, None]
        top = 6.1 * hmul * (1 + 0.05 * np.sin(th * 3 + layer))
        y = -0.25 + hh * top
        r = (0.42 + 3.25 * hh ** 1.4) * rmul * (1 + 0.06 * np.sin(th * 11 + layer * 2) * hh)
        P = np.stack(np.broadcast_arrays(r * np.cos(th), y, r * np.sin(th)), -1)
        uv = np.stack(np.broadcast_arrays(hh, (th - a0) / span), -1)
        m.grid(P, paper_col, paper_mat, uv)
    # 下方包住花茎的纸套
    th = np.linspace(0, 2 * np.pi, 60)[None, :]
    hh = np.linspace(0, 1, 12)[:, None]
    r = (0.48 + 0.14 * hh) * (1 + 0.08 * np.sin(th * 7))
    P = np.stack(np.broadcast_arrays(r * np.cos(th), -0.1 - hh * 2.8, r * np.sin(th)), -1)
    m.grid(P, paper_col, 2, np.stack(np.broadcast_arrays(hh * 0.9, th / 6.283), -1))
    # 缎带: 绑带 + 两个环 + 两条尾巴
    th = np.linspace(0, 2 * np.pi, 48)[None, :]
    hh = np.linspace(-1, 1, 4)[:, None]
    P = np.stack(np.broadcast_arrays(0.54 * np.cos(th), hh * 0.17, 0.54 * np.sin(th)), -1)
    m.grid(P, ribbon_col, 3)
    knot = np.array([0.0, 0.0, 0.58])
    X, Y, Z = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    for sgn in (-1, 1):
        t = np.linspace(0, 1, 40)[:, None]
        c = knot + sgn * X * (1 - np.cos(2 * np.pi * t)) * 0.80 + Y * np.sin(2 * np.pi * t) * 0.46 + Z * (1 - np.cos(2 * np.pi * t)) * 0.18
        w = np.linspace(-1, 1, 5)[None, :, None] * 0.26
        tg = nz(np.gradient(c, axis=0))
        wv = nz(np.cross(tg, Z) + Z * 0.25)                    # 缎带面朝前: 宽宽的环
        m.grid(c[:, None, :] + w * wv[:, None, :], ribbon_col, 3)
        c = knot + sgn * X * 0.35 * t - Y * 1.8 * t + Z * 0.25 * np.sin(3 * t)
        m.grid(c[:, None, :] + w * (X * 0.9 + Z * 0.3), ribbon_col, 3)
    m.tube(np.linspace(knot - Y * 0.15, knot + Y * 0.15, 5), np.array([0.05, 0.16, 0.18, 0.16, 0.05]), ribbon_col, 3)
    # 局部 -> 世界, 并入总网格
    v, i = m.arrays()
    v[:, 0:3] = v[:, 0:3] @ R.T + T
    v[:, 3:6] = v[:, 3:6] @ R.T
    mesh.v.append(v)
    mesh.i.append(i + mesh.n)
    mesh.n += len(v)


def petal_grid():
    u, v = np.meshgrid(np.linspace(0, 1, NU), np.linspace(-1, 1, NV), indexing="ij")
    uv = np.stack([u, v], -1).reshape(-1, 2).astype(np.float32)
    k = (np.arange(NU - 1)[:, None] * NV + np.arange(NV - 1)[None, :]).ravel()
    idx = np.stack([k, k + NV, k + 1, k + 1, k + NV, k + NV + 1], 1).ravel().astype(np.uint32)
    return uv, idx


def build_glow():
    rows = []
    n = 2600                                            # 金粉
    p = np.stack([rng.uniform(-14, 14, n), rng.uniform(0, 15, n), rng.uniform(-6, 6, n)], 1)
    c = np.tile([1.0, 0.72, 0.35], (n, 1)) * rng.uniform(0.6, 2.2, (n, 1))
    rows.append(np.hstack([p, rng.random((n, 1)), c, rng.uniform(1.6, 2.8, (n, 1)), np.zeros((n, 1))]))
    n = 260                                             # 背景散景
    p = np.stack([rng.uniform(-60, 60, n), rng.uniform(-5, 40, n), rng.uniform(-70, -35, n)], 1)
    pal = np.array([[1.0, 0.65, 0.35], [1.0, 0.45, 0.45], [0.9, 0.8, 0.6]])
    c = pal[rng.integers(0, 3, n)] * rng.uniform(0.02, 0.09, (n, 1))
    rows.append(np.hstack([p, rng.random((n, 1)), c, rng.uniform(18, 46, (n, 1)), np.ones((n, 1))]))
    p = np.vstack(FILLER)                               # 满天星: 一簇簇小白点
    p = np.repeat(p, 5, 0) + rng.normal(0, 0.12, (len(p) * 5, 3))
    n = len(p)
    c = np.tile([1.0, 0.97, 0.92], (n, 1)) * rng.uniform(0.25, 0.9, (n, 1))
    rows.append(np.hstack([p, rng.random((n, 1)), c, rng.uniform(1.8, 3.0, (n, 1)), np.full((n, 1), 2.0)]))
    return np.vstack(rows).astype(np.float32)


def build_fall(n=34):
    b = rng.integers(0, 3, n)
    x = np.array([BUNCHES[k][4] for k in b]) + rng.normal(0, 2.0, n)
    return np.hstack([np.stack([x, rng.uniform(11, 14, n), rng.normal(0, 2, n), rng.random(n)], 1),
                      np.stack([rng.uniform(9, 15, n), rng.uniform(0.5, 1.4, n) * rng.choice([-1, 1], n),
                                rng.uniform(0.6, 0.9, n), b], 1)]).astype(np.float32)


class RoseScene:
    MSAA = 4
    CODE_LAYOUT = {"scale": 0.95, "center": (0.62, 0.5)}

    def __init__(self, eng):
        self.eng = eng
        ctx = eng.ctx
        buf = lambda a: ctx.buffer(np.ascontiguousarray(a).tobytes())
        self.p_rose = ctx.program(vertex_shader=ROSE_VS, fragment_shader=SHADE_FS)
        self.p_mesh = ctx.program(vertex_shader=MESH_VS, fragment_shader=SHADE_FS)
        self.p_fall = ctx.program(vertex_shader=FALL_VS, fragment_shader=SHADE_FS)
        self.p_glow = ctx.program(vertex_shader=GLOW_VS, fragment_shader=glfx.POINT_FS)

        mesh, rows = Mesh(), []
        for bi, b in enumerate(BUNCHES):
            build_bunch(mesh, rows, bi, *b)
        v, i = mesh.arrays()
        self.mesh = ctx.vertex_array(self.p_mesh, [(buf(v), "3f 3f 3f 1f 2f", "a_p", "a_n", "a_c", "a_m", "a_t")],
                                     index_buffer=buf(i), index_element_size=4)
        uv, pidx = petal_grid()
        rows = np.array(rows, np.float32)
        self.n_petals = len(rows)
        self.rose = ctx.vertex_array(self.p_rose, [(buf(uv), "2f", "a_uv"),
                                                   (buf(rows), "4f 4f 4f 3f/i", "a_c", "a_ax", "a_pp", "a_col")],
                                     index_buffer=buf(pidx), index_element_size=4)
        fall = build_fall()
        self.n_fall = len(fall)
        self.fall = ctx.vertex_array(self.p_fall, [(buf(uv), "2f", "a_uv"), (buf(fall), "4f 4f/i", "a_s", "a_m")],
                                     index_buffer=buf(pidx), index_element_size=4)
        self.p_fall["u_cols"].write(np.array([b[0] for b in BUNCHES], np.float32).tobytes())
        glow = build_glow()
        self.glow = ctx.vertex_array(self.p_glow, [(buf(glow), "4f 4f 1f", "a_p", "a_c", "a_k")])
        print(f"玫瑰 {len(rows) // PETALS} 朵, 花瓣 {len(rows)} 片, 网格顶点 {len(v) + len(rows) * NU * NV:,}")

    @staticmethod
    def _set(p, uni):
        for k, val in uni.items():
            if k in p:
                if isinstance(val, bytes):
                    p[k].write(val)
                else:
                    p[k].value = val

    def draw(self, t, dt):
        eng, ctx = self.eng, self.eng.ctx
        t = t * SPEED
        intro = 1.0 - (1.0 - min(t / 7.0, 1.0)) ** 3                 # 开场镜头慢慢拉远
        yaw = 0.42 * math.sin(t * 0.09) + 0.15 * (1 - intro)
        pitch = 0.20 + 0.05 * math.sin(t * 0.13) + 0.12 * (1 - intro)
        dist = 19.0 + 8.5 * intro
        target = (0.0, 6.6 + 0.8 * (1 - intro), 0.0)
        vp, eye, view, proj = eng.camera(target, dist, yaw, pitch, fov=38)
        key = np.array([-0.55, 0.75, 0.55])
        rim = np.array([0.35, 0.45, -1.0])
        uni = {"u_vp": glfx.mat_bytes(vp), "u_eye": tuple(map(float, eye)), "u_time": t,
               "u_key": tuple(key / np.linalg.norm(key)), "u_rim": tuple(rim / np.linalg.norm(rim)),
               "u_res": (eng.W, eng.H), "u_focus": float(np.linalg.norm(eye - np.array(target))), "u_coc": 6.0}
        eng.begin((0.0, 0.0, 0.0))
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)
        eng.scene_fbo.depth_mask = True
        for mirror in (1.0, 0.0):                               # 先画镜面倒影, 再画本体
            for p in (self.p_rose, self.p_mesh, self.p_fall):
                self._set(p, {**uni, "u_mirror": mirror})
            self.mesh.render(moderngl.TRIANGLES)
            self.rose.render(moderngl.TRIANGLES, instances=self.n_petals)
            self.fall.render(moderngl.TRIANGLES, instances=self.n_fall)
        # 发光粒子: 叠加, 会被花挡住
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        eng.scene_fbo.depth_mask = False
        self._set(self.p_glow, uni)
        self.glow.render(moderngl.POINTS)
        eng.scene_fbo.depth_mask = True
        ctx.disable(moderngl.DEPTH_TEST)
        eng.post(exposure=1.0, bloom=0.05, vignette=0.6, t=t, trail=0.0, dt=dt,
                 streak=0.12, streak_threshold=5.0, streak_tint=(1.0, 0.8, 0.6))


if __name__ == "__main__":
    glfx.run(RoseScene, "Rose Bouquet")
