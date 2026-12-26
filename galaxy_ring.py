"""
星空彼岸 (GPU 版)
=================
依赖:  pip install numpy moderngl glfw opencv-python
运行:  python galaxy_ring.py                      实时窗口 (拖动旋转 / 滚轮缩放 / 空格暂停 / S 截图)
导出:  python galaxy_ring.py --save galaxy.mp4 --seconds 15

两层渲染:
  1. 光线追踪层 (片元着色器, 每像素 4 倍超采样)
     行星: 程序化云带 + 漫反射 + 高光 + 菲涅尔边缘光 + 环投下的影子 + 大气辉光
     光环: 按半径分层 (内圈电光蓝涡旋 / 深蓝白色笔触带 / 卡西尼缝 / 银白条纹带 / 青蓝外缘),
           纹理沿轨道方向拉长成"笔触", 每一圈按开普勒速度转 (内快外慢), 行星在环上投下阴影
  2. 粒子层 (深度测试, 会被行星挡住)
     环外缘的碎粒、两条向外甩出的彩色碎屑流、漂浮的散景光点、三颗小卫星、星空
"""
import math

import numpy as np
import moderngl

import glfx

rng = np.random.default_rng(11)
R_OUT = 5.4

# ------------------------------------------------------------------ 光线追踪 (行星 + 光环)
RAY_FS = """
#version 330
uniform mat4 u_inv_vp;
uniform mat4 u_vp;
uniform vec3 u_eye;
uniform vec3 u_light;
uniform float u_time;
uniform vec2 u_res;
in vec2 v_uv;
out vec4 f;

float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
    vec3 i = floor(x), g = fract(x);
    g = g * g * (3.0 - 2.0 * g);
    return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), g.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), g.x), g.y),
               mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), g.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), g.x), g.y), g.z);
}
float fbm(vec3 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 5; i++) { s += a * noise(p); p = p * 2.03 + vec3(1.7, 9.2, 3.1); a *= 0.5; } return s; }
float band(float r, float a, float b, float w) { return smoothstep(a - w, a + w, r) * (1.0 - smoothstep(b - w, b + w, r)); }

const float R_IN = 1.20;
const float R_OUT = 5.40;

// 光环: 返回 rgb = 发光颜色 (HDR), a = 不透明度
vec4 ring(float r, float th) {
    if (r < R_IN - 0.05 || r > R_OUT + 0.3) return vec4(0.0);
    float a = th - 0.5 * pow(r, -1.5) * u_time;            // 开普勒差速旋转
    vec2 cs = vec2(cos(a), sin(a)) * r;
    float s1 = fbm(vec3(r * 36.0, cs * 2.0));                // 沿轨道拉长的笔触
    float s2 = fbm(vec3(r * 95.0, cs * 3.5) + 7.0);          // 更细的笔触
    float rl = fbm(vec3(r * 22.0, 0.0, 0.0));               // 纯径向细环纹
    float rl2 = noise(vec3(r * 140.0, 0.0, 3.0));
    float stroke = smoothstep(0.60, 0.80, s2);
    float gaps = smoothstep(0.46, 0.60, rl) * (0.2 + 0.8 * smoothstep(0.3, 0.6, rl2));   // 黑色环缝
    float ragged = R_OUT - 0.35 * fbm(vec3(cs * 1.6, 2.0));  // 参差的外缘
    float wg = band(r, R_IN, 2.35, 0.04);
    float wd = band(r, 2.35, 2.55, 0.04);
    float wm = band(r, 2.55, 3.55, 0.03);
    float wc = band(r, 3.55, 3.72, 0.02);
    float ws = band(r, 3.72, 4.80, 0.03);
    float we = band(r, 4.80, ragged, 0.05);
    float tg = (r - R_IN) / (2.35 - R_IN);
    // 内圈旋涡: 两臂螺旋图案整体旋转 (用 cos/sin 包装避免角度接缝)
    float sp = log(r) * 7.0 - (th - 0.35 * u_time) * 2.0;
    float swirl = fbm(vec3(cos(sp) * 1.5, sin(sp) * 1.5, r * 3.0 + u_time * 0.15));
    vec3 glow = mix(vec3(0.08, 0.50, 4.5), vec3(0.01, 0.10, 1.6), tg) * (0.40 + 1.1 * s1)
              * (0.55 + 0.9 * smoothstep(0.35, 0.75, swirl))
              + vec3(0.5, 0.85, 2.2) * stroke * 1.6 * (1.0 - tg * 0.6);
    vec3 dark = vec3(0.002, 0.012, 0.10) * (0.5 + s1);
    vec3 main_ = (vec3(0.005, 0.05, 0.55) * (0.2 + 1.3 * s1) + vec3(1.2, 1.35, 1.7) * stroke * 2.4) * gaps;
    vec3 cass = vec3(0.002, 0.006, 0.03);
    vec3 silv = (vec3(0.05, 0.09, 0.28) * (0.1 + 1.1 * s1) + vec3(1.2, 1.3, 1.5) * stroke * 2.2) * gaps;
    vec3 edge = vec3(0.04, 0.32, 1.5) * (0.30 + 1.0 * s1) + vec3(0.5, 0.8, 1.4) * stroke * 0.8;
    edge *= 0.3 + 0.9 * smoothstep(4.95, 5.3, r);
    vec3 col = glow * wg + dark * wd + main_ * wm + cass * wc + silv * ws + edge * we;
    float alpha = 0.55 * wg + 0.65 * wd + 0.85 * gaps * wm + 0.08 * wc + 0.8 * gaps * ws + 0.65 * we;
    return vec4(col, clamp(alpha, 0.0, 1.0));
}

vec3 planet(vec3 n, vec3 rd) {
    float rot = u_time * 0.07 * (1.0 + 0.7 * sin(n.y * 6.0));   // 不同纬度的云带转速不同 (急流)
    float c = cos(rot), s = sin(rot);
    vec3 m = vec3(c * n.x - s * n.z, n.y, s * n.x + c * n.z);
    float warp = fbm(m * 1.8 + 3.0);
    float b = fbm(vec3(m.y * 11.0 + warp * 1.1, m.x * 0.5, m.z * 0.5));   // 拉长成纬向云带
    vec3 alb = mix(vec3(0.004, 0.02, 0.22), vec3(0.02, 0.20, 0.95), smoothstep(0.30, 0.70, b));
    alb = mix(alb, vec3(0.35, 0.65, 1.1), smoothstep(0.68, 0.88, b) * 0.5);
    float dif = max(dot(n, u_light), 0.0);
    float sh = 1.0;                                           // 环投在行星上的影子
    if (abs(u_light.y) > 1e-3) {
        float tt = -n.y / u_light.y;
        if (tt > 0.0) { vec3 h = n + u_light * tt; sh = 1.0 - 0.85 * ring(length(h.xz), atan(h.z, h.x)).a; }
    }
    float dif2 = pow(dif, 1.4);                                // 明暗交界更分明
    vec3 col = alb * (dif2 * sh * 2.0 + 0.012);
    vec3 hv = normalize(u_light - rd);
    col += pow(max(dot(n, hv), 0.0), 55.0) * 0.8 * sh * vec3(0.7, 0.85, 1.0);   // 高光
    float fr = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
    col += fr * vec3(0.15, 0.45, 1.4) * (0.15 + 1.2 * dif);                         // 边缘光
    return col;
}

// 追踪一条光线: rgb = 颜色, a = 行星命中距离 (没命中为 -1)
vec4 trace(vec2 frag) {
    vec2 ndc = frag / u_res * 2.0 - 1.0;
    vec4 far_ = u_inv_vp * vec4(ndc, 1.0, 1.0);
    vec3 ro = u_eye, rd = normalize(far_.xyz / far_.w - ro);
    float b = dot(ro, rd), c = dot(ro, ro) - 1.0, d = b * b - c;
    float ts = (d > 0.0) ? -b - sqrt(d) : -1.0;
    vec3 col = vec3(0.0);
    if (ts > 0.0) col = planet(normalize(ro + rd * ts), rd);
    else {                                                     // 大气辉光
        float tc = max(-b, 0.0);
        float dist = length(ro + rd * tc);
        col += exp(-max(dist - 1.0, 0.0) * 9.0) * vec3(0.10, 0.35, 1.2) * 0.9;
    }
    if (abs(rd.y) > 1e-5) {
        float tr = -ro.y / rd.y;
        if (tr > 0.0 && (ts < 0.0 || tr < ts)) {
            vec3 h = ro + rd * tr;
            vec4 rg = ring(length(h.xz), atan(h.z, h.x));
            float pb = dot(h, u_light), pc = dot(h, h) - 1.0, pd = pb * pb - pc;
            float lit = (pd > 0.0 && -pb - sqrt(pd) > 0.0) ? 0.18 : 1.0;   // 行星投在环上的影子
            col = rg.rgb * lit + col * (1.0 - rg.a);
        }
    }
    return vec4(col, ts);
}

void main() {
    vec4 acc = vec4(0.0);
    float ts = 1e9;
    vec2 o[4] = vec2[](vec2(0.125, 0.375), vec2(-0.375, 0.125), vec2(0.375, -0.125), vec2(-0.125, -0.375));
    for (int i = 0; i < 4; i++) {
        vec4 r = trace(gl_FragCoord.xy + o[i]);
        acc.rgb += r.rgb;
        if (r.a > 0.0) ts = min(ts, r.a);
    }
    f = vec4(acc.rgb * 0.25, 1.0);
    if (ts < 1e8) {
        vec2 ndc = gl_FragCoord.xy / u_res * 2.0 - 1.0;
        vec4 far_ = u_inv_vp * vec4(ndc, 1.0, 1.0);
        vec3 rd = normalize(far_.xyz / far_.w - u_eye);
        vec4 cp = u_vp * vec4(u_eye + rd * ts, 1.0);
        gl_FragDepth = cp.z / cp.w * 0.5 + 0.5;
    } else {
        gl_FragDepth = 1.0;
    }
}
"""

# ------------------------------------------------------------------ 粒子
COMMON = glfx.POINT_VS_HEADER + """
uniform vec3 u_light;
float shadow(vec3 h) {          // 行星的影子
    float b = dot(h, u_light), c = dot(h, h) - 1.0, d = b * b - c;
    return (d > 0.0 && -b - sqrt(d) > 0.0) ? 0.15 : 1.0;
}
"""

GRAIN_VS = COMMON + """
in vec4 a_p;      // x 半径, y 初始角, z 厚度偏移, w 大小
in vec4 a_c;      // rgb 颜色, a 相位
void main() {
    float r = a_p.x;
    float th = a_p.y + 0.5 * pow(r, -1.5) * u_time;
    vec3 p = vec3(cos(th) * r, a_p.z, sin(th) * r);
    float tw = 0.6 + 0.4 * sin(a_c.a + u_time * 2.0);
    emit(p, a_p.w, a_c.rgb * tw * shadow(p), 0.0);
}
"""

DEBRIS_VS = COMMON + """
in vec4 a_p;      // x 起始半径, y 角度, z 高度系数, w 大小
in vec4 a_c;      // rgb 颜色, a 相位
in vec2 a_m;      // x 外飞速度, y 外飞范围
void main() {
    float travel = a_m.y > 0.0 ? mod(a_c.a * 3.0 + u_time * a_m.x, a_m.y) : 0.0;
    float r = a_p.x + travel;
    float th = a_p.y + 0.5 * pow(r, -1.5) * u_time * 0.8 + 0.05 * travel;
    vec3 p = vec3(cos(th) * r, a_p.z * (0.3 + travel * 0.6), sin(th) * r);
    float fade = a_m.y > 0.0 ? smoothstep(0.0, 0.8, travel) * (1.0 - smoothstep(a_m.y * 0.7, a_m.y, travel)) : 1.0;
    float tw = 0.55 + 0.45 * sin(a_c.a * 9.0 + u_time * 1.7);
    emit(p, a_p.w, a_c.rgb * tw * fade * shadow(p), a_p.w > 4.0 ? 1.0 : 0.0);
}
"""

STAR_VS = COMMON + """
in vec4 a_p;      // xyz 方向, w 大小
in vec4 a_c;
void main() {
    vec3 p = u_eye + a_p.xyz * 300.0;
    float tw = 0.5 + 0.5 * sin(a_c.a + u_time * (1.0 + fract(a_c.a) * 2.0));
    emit(p, a_p.w, a_c.rgb * (0.3 + 0.7 * tw * tw), 0.0);
}
"""

MOON_VS = """
#version 330
uniform mat4 u_vp;
uniform vec2 u_res;
uniform float u_time;
uniform float u_proj11;
in vec4 a_m;      // x 轨道半径, y 倾角, z 初相, w 星球半径
in vec3 a_c;
out vec3 v_col;
void main() {
    float a = a_m.z + 0.5 * pow(a_m.x, -1.5) * u_time;
    vec3 p = vec3(cos(a) * a_m.x, sin(a) * a_m.x * sin(a_m.y), sin(a) * a_m.x * cos(a_m.y));
    vec4 c = u_vp * vec4(p, 1.0);
    gl_Position = c;
    gl_PointSize = 2.0 * a_m.w * u_proj11 * u_res.y * 0.5 / c.w;
    v_col = a_c;
}
"""

MOON_FS = """
#version 330
uniform vec2 u_ldir;      // 屏幕空间光照方向
in vec3 v_col;
out vec4 f;
void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    p.y = -p.y;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;
    vec3 n = vec3(p, sqrt(1.0 - r2));
    float dif = max(dot(n, normalize(vec3(u_ldir, 0.55))), 0.0);
    float rim = pow(1.0 - n.z, 2.5);
    float aa = smoothstep(1.0, 0.9, r2);
    float spec = pow(max(dot(reflect(-normalize(vec3(u_ldir, 0.55)), n), vec3(0, 0, 1)), 0.0), 30.0);
    f = vec4((v_col * (0.03 + 1.2 * dif) + vec3(0.6, 0.75, 1.0) * spec * 0.6 + vec3(0.2, 0.5, 1.3) * rim * 0.7) * aa, 1.0);
}
"""


def f4(*cols):
    return np.stack(cols, 1).astype(np.float32)


def build_grains():
    """环上的碎粒: 外缘最密, 形成参差的边; 环面上也撒一些亮粒"""
    parts = []
    def add(n, r, size, col, bright):
        y = rng.normal(0, 0.012, n) * r
        parts.append(np.hstack([f4(r, rng.uniform(0, 2 * np.pi, n), y, size),
                                np.hstack([col * bright[:, None], rng.uniform(0, 2 * np.pi, (n, 1))])]).astype(np.float32))
    n = 70000       # 外缘: 更少但更大的"碎块"
    r = R_OUT - 0.5 + np.abs(rng.normal(0, 0.28, n)) * np.where(rng.random(n) < 0.8, 1.0, 2.5)
    col = np.where(rng.random((n, 1)) < 0.7, [[0.12, 0.40, 1.0]], [[0.75, 0.88, 1.0]])
    add(n, r, rng.uniform(1.8, 4.2, n), col, rng.uniform(0.15, 0.7, n) ** 1.5 * 0.9)
    n = 120000      # 环面
    r = rng.uniform(1.25, R_OUT - 0.4, n)
    col = np.where(rng.random((n, 1)) < 0.5, [[0.2, 0.5, 1.0]], [[0.9, 0.95, 1.0]])
    add(n, r, rng.uniform(1.6, 2.4, n), col, rng.uniform(0.1, 1.0, n) ** 3 * 1.0)
    return np.vstack(parts)


def build_debris():
    pal = np.array([[1.0, 0.70, 0.28], [1.0, 0.45, 0.15], [0.30, 0.50, 1.0], [0.95, 0.95, 1.0], [0.65, 0.40, 1.0], [0.4, 0.85, 1.0]])
    parts = []
    # 两条甩出去的碎屑流
    # 1.22 ≈ 环靠近相机的一侧: 近侧往环下方甩 (画面右下), 远侧往上方甩 (画面左上)
    for th0, n, side in ((1.22, 2600, -1.0), (1.22 + np.pi, 1800, 1.0)):
        r0 = R_OUT + rng.exponential(0.5, n)
        th = th0 + rng.normal(0, 0.22, n)
        hz = side * np.abs(rng.normal(0.3, 0.35, n))      # 甩出环平面 (一上一下)
        big = rng.random(n) < 0.22
        size = np.where(big, rng.uniform(4.5, 10.0, n), rng.uniform(2.0, 3.8, n))
        col = pal[rng.choice(6, n, p=[0.22, 0.12, 0.2, 0.3, 0.06, 0.1])]
        bright = rng.uniform(0.4, 1.0, n) ** 2 * np.where(big, 1.6, 3.0)
        parts.append(np.hstack([f4(r0, th, hz, size), np.hstack([col * bright[:, None], rng.random((n, 1))]),
                                f4(rng.uniform(0.08, 0.25, n), np.full(n, 5.0))]))
    # 环附近漂浮的白色碎屑
    n = 4000
    r = R_OUT * rng.uniform(0.85, 1.6, n)
    big = rng.random(n) < 0.05
    parts.append(np.hstack([f4(r, rng.uniform(0, 2 * np.pi, n), rng.normal(0, 0.25, n) / 0.3 * (r - 3.5) * 0.15,
                               np.where(big, rng.uniform(4, 7, n), rng.uniform(1.6, 2.6, n))),
                            np.hstack([pal[rng.choice(6, n, p=[0.1, 0.03, 0.12, 0.6, 0.05, 0.1])] * rng.uniform(0.2, 1.0, (n, 1)) ** 2 * 2.0,
                                       rng.random((n, 1))]),
                            np.zeros((n, 2))]))
    return np.vstack(parts).astype(np.float32)


def build_stars(n=5000):
    v = rng.normal(0, 1, (n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    col = np.where(rng.random((n, 1)) < 0.75, [[0.85, 0.9, 1.0]], [[1.0, 0.85, 0.65]])
    b = rng.uniform(0.05, 1.0, n) ** 4 * 2.5
    return np.hstack([v, rng.uniform(1.6, 2.6, (n, 1)), col * b[:, None], rng.uniform(0, 100, (n, 1))]).astype(np.float32)


class GalaxyScene:
    def __init__(self, eng):
        self.eng = eng
        ctx = eng.ctx
        self.p_ray = ctx.program(vertex_shader=glfx.FULLSCREEN_VS, fragment_shader=RAY_FS)
        self.vao_ray = ctx.vertex_array(self.p_ray, [])
        mk = lambda vs: ctx.program(vertex_shader=vs, fragment_shader=glfx.POINT_FS)
        self.p_grain, self.p_debris, self.p_star = mk(GRAIN_VS), mk(DEBRIS_VS), mk(STAR_VS)
        self.p_moon = ctx.program(vertex_shader=MOON_VS, fragment_shader=MOON_FS)
        g, d, s = build_grains(), build_debris(), build_stars()
        self.grain = (ctx.vertex_array(self.p_grain, [(ctx.buffer(g.tobytes()), "4f 4f", "a_p", "a_c")]), len(g))
        self.debris = (ctx.vertex_array(self.p_debris, [(ctx.buffer(d.tobytes()), "4f 4f 2f", "a_p", "a_c", "a_m")]), len(d))
        self.stars = (ctx.vertex_array(self.p_star, [(ctx.buffer(s.tobytes()), "4f 4f", "a_p", "a_c")]), len(s))
        moons = np.array([[7.2, 0.10, 1.0, 0.13, 0.04, 0.25, 0.95],
                          [8.6, -0.18, 3.6, 0.09, 0.30, 0.45, 0.85],
                          [10.5, 0.22, 5.2, 0.16, 0.03, 0.18, 0.80]], np.float32)
        self.moons = ctx.vertex_array(self.p_moon, [(ctx.buffer(moons.tobytes()), "4f 3f", "a_m", "a_c")])

    @staticmethod
    def _set(p, uni):
        for k, v in uni.items():
            if k in p:
                if isinstance(v, bytes):
                    p[k].write(v)
                else:
                    p[k].value = v

    def draw(self, t, dt):
        eng, ctx = self.eng, self.eng.ctx
        yaw = 0.35 + 0.12 * math.sin(t * 0.05)
        pitch = 0.31 + 0.03 * math.sin(t * 0.07)
        vp, eye, view, proj = eng.camera((0, 0, 0), 18.5, yaw, pitch, roll=-0.95, fov=30)
        # 光从屏幕左上方 + 偏向相机一侧照过来
        right, up, back = view[0, :3], view[1, :3], view[2, :3]
        light = -0.72 * right + 0.58 * up + 0.38 * back
        light = light / np.linalg.norm(light)
        uni = {"u_vp": glfx.mat_bytes(vp), "u_inv_vp": glfx.mat_bytes(np.linalg.inv(vp)), "u_eye": tuple(map(float, eye)),
               "u_light": tuple(map(float, light)), "u_time": t, "u_res": (eng.W, eng.H),
               "u_focus": float(np.linalg.norm(eye)), "u_coc": 6.0, "u_proj11": float(proj[1, 1]),
               "u_ldir": (-0.62, 0.62)}

        eng.begin((0, 0, 0))
        # 1) 光线追踪层: 写颜色 + 行星深度
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.depth_func = "1"
        eng.hdr_fbo.depth_mask = True
        self._set(self.p_ray, uni)
        self.vao_ray.render(moderngl.TRIANGLES, vertices=3)
        # 2) 粒子层: 深度测试 (被行星挡住), 不写深度, 叠加混合
        ctx.depth_func = "<"
        eng.hdr_fbo.depth_mask = False
        for p in (self.p_grain, self.p_debris, self.p_star, self.p_moon):
            self._set(p, uni)
        self.stars[0].render(moderngl.POINTS)
        self.grain[0].render(moderngl.POINTS)
        self.debris[0].render(moderngl.POINTS)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA   # 卫星是实心的
        self.moons.render(moderngl.POINTS)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        eng.hdr_fbo.depth_mask = True
        ctx.disable(moderngl.DEPTH_TEST)
        eng.post(exposure=0.85, bloom=0.045, vignette=0.5, t=t, trail=0.05, dt=dt,
                 streak=0.22, streak_threshold=3.0, streak_tint=(0.35, 0.6, 1.0))


if __name__ == "__main__":
    glfx.run(GalaxyScene, "Galaxy Ring")
