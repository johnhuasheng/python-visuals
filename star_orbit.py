"""
星际轨道 —— 空间站展开 (GPU 网格版)
===================================
依赖:  pip install numpy moderngl glfw opencv-python
运行:  python star_orbit.py                       实时窗口 (拖动旋转 / 滚轮缩放 / 空格暂停 / C 代码 / S 截图)
导出:  python star_orbit.py --save orbit.mp4 --seconds 16
       python star_orbit.py --code --save orbit_code.mp4             带代码编辑器

剧情 (每 26 秒循环一次):
  0.0s  中心一道闪光, 冲击波向外扩散
  0.3s  核心舱从光点里 "长" 出来 (带回弹)
  1.0s  两侧桁架一节一节伸出 (伸缩式)
  1.3s  两个居住环: 辐条向外伸, 8 段环片从中心飞出拼成圆环, 然后开始自转
  1.9s  末端舱段滑出, 天线展开
  2.3s  8 组太阳能帆板: 先整体放平, 再像手风琴一样 "啪啪啪" 展开
  3.2s  散热板展开, 航行灯亮起
  每个部件出现时先是蓝色全息线框, 再 "实体化" 成金属外壳
  22s 后整个空间站快速收回, 再重新展开
背景: 光线追踪的行星 (海洋 / 大陆 / 云层 / 夜景灯光 / 大气辉光) + 太阳 + 星空
"""
import math

import numpy as np
import moderngl

import glfx

SPEED = 1.0
CYCLE = 26.0
rng = np.random.default_rng(2049)
SUN = np.array([-0.62, 0.50, 0.60])
SUN = SUN / np.linalg.norm(SUN)

# ------------------------------------------------------------------ 着色器
STATION_VS = """
#version 330
uniform mat4 u_vp;
uniform mat4 u_model;
in vec3 a_p;
in vec3 a_n;
in float a_m;
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_lp;
out float v_m;
void main() {
    vec4 w = u_model * vec4(a_p, 1.0);
    v_pos = w.xyz;
    v_nrm = mat3(u_model) * a_n;
    v_lp = a_p;
    v_m = a_m;
    gl_Position = u_vp * w;
}
"""

STATION_FS = """
#version 330
uniform vec3 u_eye;
uniform vec3 u_sun;
uniform float u_solid;     // 0 = 全息线框, 1 = 实体
uniform float u_time;
uniform float u_lights;    // 舱窗灯光
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_lp;
in float v_m;
out vec4 f;
float h13(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float grid(vec2 p, float w) { vec2 g = abs(fract(p) - 0.5); return smoothstep(0.5 - w, 0.5, max(g.x, g.y)); }   // 1 = 在格线上
float cell(vec2 p, float r) { vec2 g = abs(fract(p) - 0.5); return 1.0 - smoothstep(r - 0.03, r, max(g.x, g.y)); }  // 1 = 在小方块里
void main() {
    vec3 V = normalize(u_eye - v_pos);
    vec3 N = dot(v_nrm, v_nrm) > 1e-10 ? normalize(v_nrm) : V;
    if (dot(N, V) < 0.0) N = -N;
    int m = int(v_m + 0.5);
    vec3 H = normalize(u_sun + V);
    float dif = max(dot(N, u_sun), 0.0);
    float NV = max(dot(N, V), 0.0);
    float fres = pow(1.0 - NV, 4.0);
    vec3 sunC = vec3(1.0, 0.95, 0.88) * 2.1;
    vec3 earth = vec3(0.10, 0.20, 0.42) * (0.5 + 0.5 * max(-N.y, 0.0));   // 行星反照
    vec3 lp = v_lp;
    vec3 alb; float spec = 0.0, sp = 40.0;
    vec3 emis = vec3(0.0);
    if (m == 0) {                       // 白色舱壁: 面板拼缝
        float seam = max(grid(vec2(lp.x * 1.2, atan(lp.z, lp.y) * 2.5), 0.03), grid(lp.xz * 1.5, 0.02));
        alb = vec3(0.50, 0.51, 0.53) * (0.90 + 0.10 * h13(floor(lp * 2.0))) * (1.0 - 0.45 * seam);
        spec = 0.25; sp = 30.0;
    } else if (m == 1) {                // 金色隔热箔: 皱褶闪光
        float cr = h13(floor(lp * 9.0));
        alb = vec3(0.55, 0.36, 0.10) * (0.7 + 0.5 * cr);
        spec = 1.2 * (0.4 + cr); sp = 25.0;
    } else if (m == 2) {                // 太阳能电池片
        vec2 c = lp.xz * vec2(5.0, 5.0);
        float line = grid(c, 0.035);
        float frame = step(1.44, abs(lp.x));
        alb = mix(vec3(0.010, 0.018, 0.060), vec3(0.45, 0.45, 0.48), max(line * 0.35, frame));
        spec = 2.5; sp = 90.0;
        emis = vec3(0.05, 0.10, 0.35) * fres * 1.5;                       // 掠射时的蓝色反光
    } else if (m == 3) {                // 深色桁架
        alb = vec3(0.18, 0.19, 0.21); spec = 0.5; sp = 50.0;
    } else if (m == 4) {                // 居住环: 一排排亮着的舷窗
        float ang = atan(lp.z, lp.y);
        float band = step(abs(v_lp.x), 0.24);
        float win = cell(vec2(ang * 30.0, lp.x * 3.0), 0.22) * band;
        float on = step(0.25, h13(floor(vec3(ang * 30.0, lp.x * 3.0, 1.0))));
        alb = vec3(0.48, 0.49, 0.50) * (1.0 - 0.7 * win);
        emis = vec3(1.0, 0.78, 0.45) * win * on * 2.2 * u_lights;
        spec = 0.3;
    } else {                            // 白色散热板: 竖条纹
        alb = vec3(0.60, 0.62, 0.64) * (0.85 + 0.15 * step(0.5, fract(lp.x * 4.0)));
        spec = 0.3;
    }
    vec3 lit = alb * (sunC * dif + earth + 0.015) + sunC * spec * pow(max(dot(N, H), 0.0), sp) * 0.25
             + vec3(0.25, 0.4, 0.8) * fres * 0.12 + emis;
    // 全息线框: 蓝色边缘光 + 网格线 + 自上而下的扫描线
    float gl = max(grid(v_pos.xy * 1.6, 0.04), grid(v_pos.yz * 1.6, 0.04));
    float scan = smoothstep(0.08, 0.0, abs(fract(v_pos.y * 0.15 - u_time * 1.5) - 0.5));
    vec3 holo = vec3(0.25, 0.75, 1.6) * (0.05 + 1.6 * fres + 0.9 * gl + 1.2 * scan);
    vec3 col = mix(holo, lit, u_solid);
    col += vec3(0.4, 0.9, 2.0) * smoothstep(0.0, 0.25, u_solid) * (1.0 - smoothstep(0.25, 1.0, u_solid)) * 0.35;   // 实体化瞬间一闪
    f = vec4(max(col, vec3(0.0)), 1.0);
}
"""

SKY_FS = """
#version 330
uniform mat4 u_inv_vp;
uniform vec3 u_eye;
uniform vec3 u_sun;
uniform float u_time;
uniform vec2 u_res;
in vec2 v_uv;
out vec4 f;
float h13(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float noise(vec3 x) {
    vec3 i = floor(x), g = fract(x);
    g = g * g * (3.0 - 2.0 * g);
    return mix(mix(mix(h13(i), h13(i + vec3(1, 0, 0)), g.x), mix(h13(i + vec3(0, 1, 0)), h13(i + vec3(1, 1, 0)), g.x), g.y),
               mix(mix(h13(i + vec3(0, 0, 1)), h13(i + vec3(1, 0, 1)), g.x), mix(h13(i + vec3(0, 1, 1)), h13(i + vec3(1, 1, 1)), g.x), g.y), g.z);
}
float fbm(vec3 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 6; i++) { s += a * noise(p); p = p * 2.02 + 3.1; a *= 0.5; } return s; }
const vec3 PC = vec3(0.0, -140.0, -60.0);
const float PR = 120.0;
void main() {
    vec2 ndc = gl_FragCoord.xy / u_res * 2.0 - 1.0;
    vec4 fp = u_inv_vp * vec4(ndc, 1.0, 1.0);
    vec3 rd = normalize(fp.xyz / fp.w - u_eye);
    vec3 col = vec3(0.0);
    // 太阳
    float sd = max(dot(rd, u_sun), 0.0);
    col += vec3(1.0, 0.9, 0.75) * (pow(sd, 2000.0) * 60.0 + pow(sd, 80.0) * 0.6 + pow(sd, 8.0) * 0.04);
    // 行星
    vec3 oc = u_eye - PC;
    float b = dot(oc, rd), c = dot(oc, oc) - PR * PR, d = b * b - c;
    float tclose = -b;
    float hdist = length(oc + rd * tclose) - PR;                  // 视线离行星表面最近的高度
    if (d > 0.0 && -b - sqrt(d) > 0.0) {
        vec3 p = u_eye + rd * (-b - sqrt(d));
        vec3 n = normalize(p - PC);
        float a = u_time * 0.004;
        vec3 q = vec3(n.x * cos(a) - n.z * sin(a), n.y, n.x * sin(a) + n.z * cos(a)) * 3.0;
        float land = smoothstep(0.52, 0.56, fbm(q * 1.3));
        float cloud = smoothstep(0.55, 0.80, fbm(q * 3.4 + vec3(u_time * 0.01, 0.0, 0.0)));
        vec3 alb = mix(vec3(0.004, 0.018, 0.06), mix(vec3(0.05, 0.08, 0.03), vec3(0.16, 0.12, 0.07), fbm(q * 4.0)), land);
        alb = mix(alb, vec3(0.75), cloud);
        float dl = dot(n, u_sun);
        float lit = max(dl, 0.0);
        col = alb * lit * 2.4;
        col += vec3(1.0, 0.6, 0.25) * land * (1.0 - cloud) * smoothstep(0.62, 0.8, fbm(q * 14.0)) * smoothstep(0.05, -0.15, dl) * 0.5; // 夜景灯光
        vec3 R = reflect(rd, n);
        col += vec3(1.0, 0.9, 0.7) * pow(max(dot(R, u_sun), 0.0), 60.0) * (1.0 - land) * (1.0 - cloud) * 1.5;           // 海面反光
        float fr = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
        col += vec3(0.25, 0.55, 1.4) * fr * (0.15 + 1.4 * smoothstep(-0.2, 0.4, dl));                                  // 大气
    } else {
        col += vec3(0.2, 0.5, 1.3) * exp(-max(hdist, 0.0) * 0.35) * smoothstep(-0.3, 0.3, dot(normalize(oc + rd * tclose), u_sun)) * 1.2;
    }
    f = vec4(col, 1.0);
}
"""

POINTS_VS = glfx.POINT_VS_HEADER + """
in vec4 a_p;      // xyz, w 大小
in vec4 a_c;      // rgb, w 形状
void main() { emit(a_p.xyz, a_p.w, a_c.rgb, a_c.w); }
"""

STAR_VS = glfx.POINT_VS_HEADER + """
in vec4 a_p;
void main() {
    float tw = 0.6 + 0.4 * sin(a_p.w * 90.0 + u_time * 1.7);
    emit(u_eye + a_p.xyz * 400.0, 1.7, vec3(0.85, 0.9, 1.0) * fract(a_p.w * 7.3) * 1.2 * tw, 0.0);
}
"""

BURST_VS = glfx.POINT_VS_HEADER + """
uniform float u_burst;     // 闪光后经过的秒数
in vec4 a_d;               // 方向, 速度
in vec4 a_c;               // rgb, 平面环标记
void main() {
    float t = u_burst;
    float r = a_d.w * (1.0 - exp(-t * 2.2)) * 1.0;
    vec3 p = a_d.xyz * r;
    float fade = exp(-t * 2.4) * step(0.0, t);
    emit(p, 2.4 + a_c.w * 1.2, a_c.rgb * fade * 1.8, 0.0);
}
"""


# ------------------------------------------------------------------ 网格生成
def nz(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


class Mesh:
    def __init__(self):
        self.v, self.i, self.n = [], [], 0

    def tri(self, P, N, mat, idx):
        self.v.append(np.hstack([P, N, np.full((len(P), 1), float(mat))]))
        self.i.append(np.asarray(idx, np.uint32) + self.n)
        self.n += len(P)

    def grid(self, P, mat, flat=False):
        nu, nv, _ = P.shape
        N = nz(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
        k = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)[None, :]).ravel()
        self.tri(P.reshape(-1, 3), N.reshape(-1, 3), mat, np.stack([k, k + nv, k + 1, k + 1, k + nv, k + nv + 1], 1).ravel())

    def box(self, c, s, mat, R=np.eye(3)):
        c, s = np.asarray(c, float), np.asarray(s, float) / 2
        P, N, I = [], [], []
        for ax in range(3):
            for sg in (-1, 1):
                n = np.zeros(3); n[ax] = sg
                u = np.zeros(3); u[(ax + 1) % 3] = 1
                w = np.zeros(3); w[(ax + 2) % 3] = 1
                base = len(P)
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    P.append(n * s + u * a * s + w * b * s)
                    N.append(n)
                I += [base, base + 1, base + 2, base, base + 2, base + 3]
        P = np.array(P) @ R.T + c
        self.tri(P, np.array(N) @ R.T, mat, I)

    def cyl(self, p0, p1, r, mat, segs=24, caps=True):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        ax = p1 - p0
        L = np.linalg.norm(ax)
        z = ax / L
        h = np.array([0, 1.0, 0]) if abs(z[1]) < 0.9 else np.array([1.0, 0, 0])
        x = nz(np.cross(h, z)); y = np.cross(z, x)
        a = np.linspace(0, 2 * np.pi, segs + 1)
        ring = np.cos(a)[:, None] * x + np.sin(a)[:, None] * y
        P = np.stack([p0 + ring * r, p1 + ring * r], 0)
        self.grid(P, mat)
        if caps:
            for pc, sg in ((p0, -1), (p1, 1)):
                P = np.vstack([pc[None], pc + ring * r])
                k = np.arange(1, segs + 1)
                self.tri(P, np.tile(z * sg, (len(P), 1)), mat, np.stack([np.zeros_like(k), k, k + 1], 1).ravel())

    def beam(self, p0, p1, t, mat=3):
        self.cyl(p0, p1, t, mat, segs=4, caps=False)

    def arrays(self):
        return np.vstack(self.v).astype(np.float32), np.concatenate(self.i)


def truss(L, h=0.45, mat=3):
    """沿 +X 从 0 到 L 的方形桁架: 4 根主梁 + 每个面 Z 字形斜撑"""
    m = Mesh()
    cs = [(h, h), (-h, h), (-h, -h), (h, -h)]
    for y, z in cs:
        m.beam((0, y, z), (L, y, z), 0.05, mat)
    n = max(int(L / 0.9), 1)
    for k in range(4):
        (y0, z0), (y1, z1) = cs[k], cs[(k + 1) % 4]
        for j in range(n):
            xa, xb = j * L / n, (j + 1) * L / n
            if j % 2:
                xa, xb = xb, xa
            m.beam((xa, y0, z0), (xb, y1, z1), 0.03, mat)
    for x in (0.02, L - 0.02):
        for k in range(4):
            (y0, z0), (y1, z1) = cs[k], cs[(k + 1) % 4]
            m.beam((x, y0, z0), (x, y1, z1), 0.04, mat)
    return m


def torus_arc(R, r, a0, a1, mat, nu=40, nv=20):
    u = np.linspace(a0, a1, nu)[:, None]
    v = np.linspace(0, 2 * np.pi, nv)[None, :]
    rr = R + r * np.cos(v)
    P = np.stack(np.broadcast_arrays(r * np.sin(v), rr * np.cos(u), rr * np.sin(u)), -1)
    m = Mesh()
    m.grid(P, mat)
    # 两端封口 (一圈环片拼好之前能看到断面)
    for a in (a0, a1):
        c = np.array([0, R * math.cos(a), R * math.sin(a)])
        m.cyl(c - np.array([0, -math.sin(a), math.cos(a)]) * 0.01, c + np.array([0, -math.sin(a), math.cos(a)]) * 0.01, r * 0.98, 0, segs=16)
    return m


def dish(R=1.5, depth=0.45, mat=0):
    """抛物面天线, 口朝 +X"""
    m = Mesh()
    rho = np.linspace(0.05, R, 14)[:, None]
    a = np.linspace(0, 2 * np.pi, 33)[None, :]
    P = np.stack(np.broadcast_arrays(depth * (rho / R) ** 2, rho * np.cos(a), rho * np.sin(a)), -1)
    m.grid(P, mat)
    for k in range(3):
        aa = k * 2 * math.pi / 3
        m.beam((depth, R * 0.9 * math.cos(aa), R * 0.9 * math.sin(aa)), (1.3, 0, 0), 0.025, 3)
    m.cyl((1.2, 0, 0), (1.45, 0, 0), 0.08, 1, segs=12)
    m.cyl((-0.6, 0, 0), (0.05, 0, 0), 0.12, 3, segs=12)
    return m


# ------------------------------------------------------------------ 动画工具
def clamp01(x):
    return max(0.0, min(1.0, x))


def ease_out_back(x, k=1.7):
    x = clamp01(x)
    return 1 + (k + 1) * (x - 1) ** 3 + k * (x - 1) ** 2


def ease_out(x):
    return 1 - (1 - clamp01(x)) ** 3


def ease_io(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def T(t):
    M = np.eye(4); M[:3, 3] = t; return M


def S(s):
    M = np.eye(4); M[0, 0], M[1, 1], M[2, 2] = (s, s, s) if np.isscalar(s) else s; return M


def RX(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def basis(x, y, z, o):
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, o; return M


def rodrigues(v, k, a):
    return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * np.dot(k, v) * (1 - math.cos(a))


# ------------------------------------------------------------------ 场景
class OrbitScene:
    MSAA = 4
    CODE_LAYOUT = {"scale": 0.95, "center": (0.6, 0.5)}

    def __init__(self, eng):
        self.eng = eng
        ctx = eng.ctx
        self.prog = ctx.program(vertex_shader=STATION_VS, fragment_shader=STATION_FS)
        self.p_sky = ctx.program(vertex_shader=glfx.FULLSCREEN_VS, fragment_shader=SKY_FS)
        self.p_pts = ctx.program(vertex_shader=POINTS_VS, fragment_shader=glfx.POINT_FS)
        self.p_star = ctx.program(vertex_shader=STAR_VS, fragment_shader=glfx.POINT_FS)
        self.p_burst = ctx.program(vertex_shader=BURST_VS, fragment_shader=glfx.POINT_FS)
        self.sky = ctx.vertex_array(self.p_sky, [])

        def vao(m):
            v, i = m.arrays()
            return ctx.vertex_array(self.prog, [(ctx.buffer(v.tobytes()), "3f 3f 1f", "a_p", "a_n", "a_m")],
                                    index_buffer=ctx.buffer(i.tobytes()), index_element_size=4)

        # 核心舱
        m = Mesh()
        m.cyl((-1.7, 0, 0), (1.7, 0, 0), 1.25, 0, segs=40)
        for sg in (-1, 1):
            m.cyl((sg * 1.7, 0, 0), (sg * 2.4, 0, 0), 0.9, 1, segs=32)
            m.cyl((sg * 2.4, 0, 0), (sg * 2.6, 0, 0), 0.6, 3, segs=24)
        for k in range(4):                                             # 侧面对接口
            a = k * math.pi / 2 + math.pi / 4
            d = np.array([0, math.cos(a), math.sin(a)])
            m.cyl(d * 1.2, d * 1.75, 0.35, 0, segs=16)
            m.cyl(d * 1.75, d * 1.85, 0.42, 1, segs=16)
        self.hub = vao(m)
        self.truss = vao(truss(3.4))
        # 末端舱段
        m = Mesh()
        m.cyl((0, 0, 0), (3.0, 0, 0), 0.9, 0, segs=32)
        m.cyl((3.0, 0, 0), (3.5, 0, 0), 0.6, 1, segs=24)
        for x in (0.6, 1.5, 2.4):
            m.cyl((x, 0, 0), (x + 0.12, 0, 0), 0.95, 1, segs=32, caps=False)
        self.module = vao(m)
        self.dish = vao(dish())
        # 居住环: 8 段 + 辐条
        R_RING, r_ring = 6.2, 0.55
        self.ring_r = R_RING
        self.arcs = [vao(torus_arc(R_RING, r_ring, k * math.pi / 4, (k + 1) * math.pi / 4, 4)) for k in range(8)]
        m = Mesh()
        m.cyl((0, 0, 0), (0, 1.0, 0), 0.16, 0, segs=12)
        m.cyl((0, 0.45, 0), (0, 0.55, 0), 0.24, 1, segs=12)
        self.spoke = vao(m)                                            # 单位长度, 沿 +Y, 运行时拉伸
        # 太阳能帆板 / 散热板 (单块, 沿局部 +Z 长 l, 沿 X 宽 w)
        m = Mesh(); m.box((0, 0, 0.75), (3.0, 0.05, 1.46), 2); self.panel = vao(m)
        m = Mesh(); m.box((0, 0, 0.55), (1.8, 0.04, 1.06), 5); self.radiator = vao(m)
        m = Mesh(); m.box((0, 0, 0.5), (0.12, 0.12, 1.0), 3); self.mast = vao(m)

        # 冲击波粒子
        n = 7000
        d = nz(rng.normal(0, 1, (n, 3)))
        ringp = rng.random(n) < 0.45                                   # 一部分集中在环平面 (YZ)
        d[ringp, 0] *= 0.05
        d = nz(d)
        sp = np.where(ringp, rng.uniform(14, 26, n), rng.uniform(3, 18, n))
        col = np.where(ringp[:, None], [[0.5, 0.8, 1.6]], [[1.4, 1.2, 1.0]]) * rng.uniform(0.3, 1.2, (n, 1))
        self.burst = ctx.vertex_array(self.p_burst, [(ctx.buffer(np.hstack([d, sp[:, None], col, ringp[:, None]]).astype(np.float32).tobytes()), "4f 4f", "a_d", "a_c")])
        st = nz(rng.normal(0, 1, (5000, 3)))
        self.stars = ctx.vertex_array(self.p_star, [(ctx.buffer(np.hstack([st, rng.random((5000, 1)) ** 3]).astype(np.float32).tobytes()), "4f", "a_p")])
        self.pts_buf = ctx.buffer(reserve=4096 * 32)
        self.pts = ctx.vertex_array(self.p_pts, [(self.pts_buf, "4f 4f", "a_p", "a_c")])

    # ---------- 展开进度 ----------
    @staticmethod
    def timeline(t):
        """返回 (展开时间轴 T, 闪光后秒数, 是否在收回)"""
        lt = t % CYCLE
        if lt < 22.0:
            return lt, lt, False
        back = clamp01((lt - 22.0) / 3.2)
        return 6.0 * (1 - back) ** 1.5, 99.0, True

    def draw(self, t, dt):
        eng, ctx = self.eng, self.eng.ctx
        t = t * SPEED
        Tl, burst_t, retract = self.timeline(t)
        lt = t % CYCLE
        # 相机: 一开始贴近光点, 随着展开快速后拉, 之后缓慢环绕
        pull = ease_out(lt / 4.5) if lt < 22 else 1.0
        dist = 11.0 + 25.0 * pull + 2.5 * math.sin(t * 0.11)
        yaw = 0.55 + 0.45 * pull + t * 0.035
        pitch = 0.20 + 0.12 * math.sin(t * 0.07)
        vp, eye, view, proj = eng.camera((0, 0, 0), dist, yaw, pitch, roll=0.05 * math.sin(t * 0.09), fov=42, far=2000)
        uni = {"u_vp": glfx.mat_bytes(vp), "u_inv_vp": glfx.mat_bytes(np.linalg.inv(vp)), "u_eye": tuple(map(float, eye)),
               "u_sun": tuple(map(float, SUN)), "u_time": t, "u_res": (eng.W, eng.H),
               "u_focus": float(dist), "u_coc": 3.0, "u_burst": float(burst_t)}
        for p in (self.prog, self.p_sky, self.p_pts, self.p_star, self.p_burst):
            for k, v in uni.items():
                if k in p:
                    if isinstance(v, bytes):
                        p[k].write(v)
                    else:
                        p[k].value = v

        eng.begin((0, 0, 0))
        # 1) 背景: 行星 + 太阳
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        self.sky.render(moderngl.TRIANGLES, vertices=3)
        # 2) 星空 (被行星挡住的部分在着色器里不处理, 行星很亮看不出来)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.stars.render(moderngl.POINTS)
        # 3) 空间站
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        eng.scene_fbo.depth_mask = True
        lights = []
        self.draw_station(Tl, t, lights)
        # 4) 发光点: 航行灯 + 冲击波
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        eng.scene_fbo.depth_mask = False
        if lights:
            arr = np.array(lights, np.float32)
            self.pts_buf.write(arr.tobytes())
            self.pts.render(moderngl.POINTS, vertices=len(arr))
        if burst_t < 4.0:
            self.burst.render(moderngl.POINTS)
        eng.scene_fbo.depth_mask = True
        ctx.disable(moderngl.DEPTH_TEST)
        # 中心闪光: 用一个超亮的点 + 横向光晕
        flash = math.exp(-burst_t * 3.0) * (burst_t < 4.0) * 1.0
        eng.post(exposure=1.0, bloom=0.06 + 0.15 * flash, vignette=0.5, t=t, trail=0.03, dt=dt,
                 streak=0.2 + 0.8 * flash, streak_threshold=3.0, streak_tint=(0.6, 0.8, 1.0))

    def part(self, vao, M, solid):
        p = self.prog
        p["u_model"].write(glfx.mat_bytes(M))
        p["u_solid"].value = float(solid)
        vao.render(moderngl.TRIANGLES)

    def draw_station(self, Tl, t, lights):
        p = self.prog
        p["u_lights"].value = ease_io((Tl - 3.2) / 0.8)
        mat = lambda start: ease_io((Tl - start - 0.35) / 0.7)           # 全息 -> 实体
        tilt = RX(0.25) @ np.diag([1, 1, 1, 1.0])
        G = tilt                                                       # 整站姿态
        # 闪光中心的亮点 (在核心舱完全出现前)
        if Tl < 1.0:
            a = 1.0 - ease_out(Tl / 1.0)
            lights.append([0, 0, 0, 40.0 * a + 2, 3.0 * a, 4.0 * a, 6.0 * a, 0.0])
        # 核心舱
        s = ease_out_back((Tl - 0.3) / 0.7)
        if s > 0.01:
            self.part(self.hub, G @ S(s), mat(0.3))
        # 桁架: 每侧 3 节, 伸缩式依次伸出
        for side in (-1, 1):
            for k in range(3):
                st = 1.0 + 0.22 * k
                e = ease_out((Tl - st) / 0.55)
                if e <= 0.0:
                    continue
                x_final = 2.6 + 3.4 * k
                x_start = 2.6 + 3.4 * (k - 1) if k > 0 else 0.4
                x = x_start + (x_final - x_start) * e
                M = T((side * x, 0, 0)) @ S((side * 1.0, 1, 1)) @ S((1, 0.6 + 0.4 * e, 0.6 + 0.4 * e))
                self.part(self.truss, G @ M, mat(st))
            # 末端舱段 + 天线
            e = ease_out_back((Tl - 1.9) / 0.6, 1.2)
            if e > 0.01:
                x = 12.6 + 0.0 * e
                M = T((side * (9.0 + 3.6 * e), 0, 0)) @ S((side, 1, 1)) @ S((1, e, e))
                self.part(self.module, G @ M, mat(1.9))
                lights.append([*(G @ np.array([side * (9.0 + 3.6 * e + 3.55), 0, 0, 1]))[:3], 3.0,
                               *((2.5, 2.5, 3.0) if (t * 1.3) % 1.0 < 0.08 else (0, 0, 0)), 0.0])
            e = ease_out_back((Tl - 2.6) / 0.6)
            if e > 0.01 and side > 0:
                M = T((16.1, 0, 0)) @ RX(t * 0.0) @ S(e)
                self.part(self.dish, G @ M, mat(2.6))
            if e > 0.01 and side < 0:
                M = T((-16.1, 0, 0)) @ S((-1, 1, 1)) @ S(e * 0.7)
                self.part(self.dish, G @ M, mat(2.6))
            # 太阳能帆板: 两处 x 位置, 每处 ±Z 两翼, 每翼 6 块手风琴式展开
            for wi, xw in enumerate((5.6, 10.4)):
                st = 2.3 + 0.25 * wi
                f_fold = ease_io((Tl - st - 0.35) / 0.9)                 # 手风琴展开
                f_rot = ease_out((Tl - st) / 0.45)                       # 整翼放平
                if Tl < st:
                    continue
                for zs in (-1, 1):
                    root = np.array([side * xw, 0, zs * 0.55])
                    A = np.array([1.0, 0, 0])                           # 铰链轴
                    D0 = np.array([0, 0, zs * 1.0])                     # 展开方向
                    base = -zs * (1 - f_rot) * math.pi / 2              # 先竖着贴在桁架上
                    S0 = root.copy()
                    self.part(self.mast, G @ basis(A * 0.0 + np.array([0.12, 0, 0]) * 0 + np.array([1, 0, 0]) * 1.0,
                                                    np.array([0, 1.0, 0]), np.array([0, 0, zs * 0.55 * 1.0]), np.array([side * xw, 0, 0])), mat(st))
                    for j in range(6):
                        phi = base + (zs * (1 - f_fold) * math.pi * 0.96 if j % 2 else 0.0)
                        d = rodrigues(D0, A, phi)
                        nrm = rodrigues(np.array([0, 1.0, 0]), A, phi)
                        o = S0 + nrm * 0.03 * (j % 2)
                        self.part(self.panel, G @ basis(A, nrm, d, o), mat(st))
                        S0 = S0 + d * 1.5
                    if f_fold > 0.9:                                    # 翼尖航行灯
                        tip = G @ np.array([*(S0 + np.array([side * 1.5, 0, 0])), 1.0])
                        on = (t * 0.8 + wi * 0.3) % 1.0 < 0.5
                        c = (3.0, 0.2, 0.2) if zs < 0 else (0.2, 3.0, 0.4)
                        lights.append([*tip[:3], 3.5, *(c if on else (0, 0, 0)), 0.0])
            # 散热板: ±Y 方向, 3 块
            st = 3.0
            if Tl > st:
                f_fold = ease_io((Tl - st - 0.2) / 0.7)
                f_rot = ease_out((Tl - st) / 0.4)
                for ys in (-1, 1):
                    A = np.array([1.0, 0, 0])
                    D0 = np.array([0, ys * 1.0, 0])
                    S0 = np.array([side * 8.0, ys * 0.5, 0])
                    base = ys * (1 - f_rot) * math.pi / 2
                    for j in range(3):
                        phi = base + (-ys * (1 - f_fold) * math.pi * 0.96 if j % 2 else 0.0)
                        d = rodrigues(D0, A, phi)
                        nrm = rodrigues(np.array([0, 0, 1.0]), A, phi)
                        self.part(self.radiator, G @ basis(A, nrm, d, S0 + nrm * 0.03 * (j % 2)), mat(st))
                        S0 = S0 + d * 1.1
        # 居住环: 辐条伸出 -> 环片从中心飞出 -> 自转
        spin_on = ease_io((Tl - 2.4) / 1.5)
        for ri, xr in enumerate((-0.95, 0.95)):
            spin = (1 if ri == 0 else -1) * (0.35 * spin_on) * t + ri * 0.4
            Rg = G @ T((xr, 0, 0)) @ RX(spin)
            e_sp = ease_out((Tl - 1.3) / 0.5)
            if e_sp > 0.01:
                for k in range(4):
                    a = k * math.pi / 2 + math.pi / 4
                    L = 1.1 + (self.ring_r - 1.1) * e_sp
                    M = Rg @ RX(a) @ T((0, 1.1, 0)) @ S((1, L - 1.1, 1))
                    self.part(self.spoke, M, mat(1.3))
            for k in range(8):
                st = 1.5 + 0.05 * k
                e = ease_out_back((Tl - st) / 0.6, 1.3)
                if e <= 0.01:
                    continue
                a = (k + 0.5) * math.pi / 4
                radial = np.array([0, math.cos(a), math.sin(a)])
                M = Rg @ T(-radial * self.ring_r * (1 - e)) @ T(radial * self.ring_r * (1 - e) * 0.0)
                # 环片绕自己的中心缩放 (从中心飞出时是小的)
                c = radial * self.ring_r
                M = M @ T(c) @ S(0.3 + 0.7 * min(e, 1.0)) @ T(-c)
                self.part(self.arcs[k], M, mat(st))
            if Tl > 3.4:                                               # 环上的白色航行灯
                for k in range(8):
                    a = k * math.pi / 4
                    pos = Rg @ np.array([0, (self.ring_r + 0.6) * math.cos(a), (self.ring_r + 0.6) * math.sin(a), 1.0])
                    on = (t * 1.6 + k / 8.0) % 1.0 < 0.15
                    lights.append([*pos[:3], 2.5, *((2.5, 2.4, 2.2) if on else (0.3, 0.28, 0.25)), 0.0])


if __name__ == "__main__":
    glfx.run(OrbitScene, "Star Orbit")
