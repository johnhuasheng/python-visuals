"""
心海流光 (GPU 流体版)
=====================
依赖:  pip install numpy moderngl glfw opencv-python
运行:  python heart_flow.py                       实时窗口 (拖动旋转 / 滚轮缩放 / 空格暂停 / S 截图)
导出:  python heart_flow.py --save heart.mp4 --seconds 15          1080p 60帧
       python heart_flow.py --save heart4k.mp4 --res 3840x2160      4K

整个爱心是一座"水的喷泉":
  1. 水柱      1400 根从尖端喷涌而上的水柱, 落在一个鼓起来的 3D 爱心表面
  2. 湍流场    所有水柱、光点、波浪共享同一个随时间向上"流动"的 3D 噪声场,
               相邻水柱一起摆动 -> 看起来是一整团流体, 而不是各自乱抖
  3. 水珠      水柱上的亮珠沿着水流方向移动 (像水流断成水珠)
  4. 飞溅水滴  从水柱上脱离的水滴, 按真实抛物线 (重力) 飞出、落下、落到水面消失
  5. 底部水花  尖端处不断溅起的水花
  6. 水面      从中心向外扩散的涟漪 + 波光粼粼的闪光 + 被涟漪扭曲的倒影 + 近处虚化光斑
  7. 动态拖影  运动的亮点会留下短暂的拖尾, 水流更顺滑
所有运动都在显卡顶点着色器里计算, Python 每帧只传几个数。
"""
import math

import numpy as np
import moderngl

import glfx

S = 0.5           # 爱心缩放
CENTER_Y = 7.5    # 相机对准的高度
SPEED = 0.55      # 整体速度: 1 = 原速, 0.5 = 慢一半 (水流、水滴、心跳、镜头一起变慢)
rng = np.random.default_rng(520)

# ------------------------------------------------------------------ GLSL
COMMON = glfx.POINT_VS_HEADER + """
uniform float u_beat;     // 心跳缩放
uniform float u_mirror;   // 1 = 画倒影
uniform float u_refl;     // 倒影强度
const vec3 WHITE = vec3(0.80, 0.90, 1.00);

// ---------- 噪声 / 湍流 ----------
float h13(vec3 p3) { p3 = fract(p3 * 0.1031); p3 += dot(p3, p3.zyx + 31.32); return fract((p3.x + p3.y) * p3.z); }
float vnoise(vec3 x) {
    vec3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(h13(i), h13(i + vec3(1, 0, 0)), f.x), mix(h13(i + vec3(0, 1, 0)), h13(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(h13(i + vec3(0, 0, 1)), h13(i + vec3(1, 0, 1)), f.x), mix(h13(i + vec3(0, 1, 1)), h13(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
vec3 flow3(vec3 p) { return vec3(vnoise(p), vnoise(p + vec3(17.1, 3.7, 9.2)), vnoise(p + vec3(5.3, 29.4, 13.8))) - 0.5; }
vec3 turb(vec3 p) { return flow3(p) + 0.5 * flow3(p * 2.13 + 7.1); }

// ---------- 爱心 ----------
vec2 heart(float t) {
    float s = sin(t);
    return vec2(16.0 * s * s * s,
                13.0 * cos(t) - 5.0 * cos(2.0 * t) - 2.0 * cos(3.0 * t) - cos(4.0 * t) + 17.0) * 0.5;
}
vec3 beat(vec3 p) {                       // 以爱心中部为中心缩放, 尖端基本不动
    vec3 c = vec3(0.0, 4.0, 0.0);
    return c + (p - c) * mix(1.0, u_beat, smoothstep(0.0, 3.0, p.y));
}
float pulse(float u, float head, float w) { return exp(-pow((u - head) / w, 2.0)); }

// 喷泉湍流: 噪声场随时间向上流动, 越高越乱
vec3 fountain_turb(vec3 p, float t) {
    float h = clamp(p.y / 14.5, 0.0, 1.2);
    return turb(p * 0.30 + vec3(0.0, -t * 1.1, t * 0.15)) * (0.08 + 0.8 * h * h);
}

// 一根水柱在 t 时刻、参数 u 处的位置
vec3 jet(vec4 e, vec4 c, float u, float t) {
    vec3 E = beat(e.xyz), C = beat(c.xyz);
    vec3 p = 2.0 * (1.0 - u) * u * C + u * u * E;
    return p + fountain_turb(p, t);
}

// 一根波浪丝带在 t 时刻、参数 u 处的位置
vec3 wave(vec4 a, vec4 b, vec4 c, float u, float t) {
    float br = 1.0 + 0.12 * sin(0.7 * t + c.x);
    float bump = exp(-pow((u - a.z) / a.w, 2.0)) + b.z * exp(-pow((u - b.x) / b.y, 2.0));
    float y = a.y * bump * br + 0.45 * sin(9.0 * u - 1.5 * t + c.x) * smoothstep(0.03, 0.3, u);
    float z = (b.w + c.y) * smoothstep(0.0, 0.4, u) + 0.9 * sin(3.0 * u + 0.45 * t + c.x) * u;
    vec3 p = vec3(a.x * u * 46.0, y + c.y * 0.6 * bump, z);
    // 湍流沿丝带向外流动
    p += turb(p * 0.16 + vec3(-a.x * t * 0.8, -t * 0.25, t * 0.1)) * (0.1 + 0.9 * smoothstep(0.05, 0.5, u));
    p.y = max(p.y, 0.0);
    return p;
}

// 水珠: 沿水流方向移动的亮斑
float beads(float u, float seed, float speed, float t, float freq) {
    float n = vnoise(vec3(u * freq - t * speed, seed * 13.7, seed * 3.1));
    return smoothstep(0.55, 0.95, n);
}

// 倒影: 关于水面 y=0 镜像, 被涟漪扭曲, 越往下越淡
void emit_r(vec3 p, float size, vec3 col, float shape) {
    if (u_mirror > 0.5) {
        float d = p.y;
        p.y = -p.y * 0.92;
        vec3 w = flow3(vec3(p.x * 0.45, d * 0.6, u_time * 0.9));
        p.x += 0.10 * sin(d * 2.3 - u_time * 2.1) + w.x * (0.25 + d * 0.03);
        p.z += 0.08 * sin(d * 1.7 + u_time * 1.7) + w.z * 0.3;
        col *= u_refl * exp(-d * 0.10) * (0.6 + 0.8 * w.y + 0.4);
    }
    emit(p, size, col, shape);
}
vec3 rnd3(float s) { return vec3(h13(vec3(s * 91.7, 1.3, 2.1)), h13(vec3(s * 57.3, 3.7, 4.2)), h13(vec3(s * 13.9, 5.1, 6.4))) - 0.5; }
"""

FOUNTAIN_VS = COMMON + """
in float a_u;
in vec4 a_end;     // xyz 终点, w 种子
in vec4 a_ctl;     // xyz 控制点, w 流速
in vec4 a_misc;    // x 亮度, y 粗细, z 偏移
void main() {
    float u = a_u;
    vec3 p = jet(a_end, a_ctl, u, u_time);
    float bd = beads(u, a_end.w, a_ctl.w * 38.0, u_time, 26.0);
    float head = fract(u_time * a_ctl.w + a_misc.z) * 1.4 - 0.2;
    float I = a_misc.x * (0.06 + 0.85 * bd + 1.1 * pulse(u, head, 0.035));
    I *= (0.08 + 0.92 * smoothstep(0.0, 0.10, u)) * (1.0 - 0.45 * smoothstep(0.88, 1.0, u));
    emit_r(p, a_misc.y * (0.85 + 0.6 * bd), WHITE * I, 0.0);
}
"""

CONTOUR_VS = COMMON + """
in float a_u;
in vec4 a_a;       // x 方向(±1), y 弧长, z 缩放, w 纵深
in vec4 a_b;       // x 种子, y 流速, z 偏移, w 亮度
void main() {
    float u = a_u;
    float t = 3.14159265 - a_a.x * u * a_a.y;
    vec3 p = beat(vec3(heart(t) * a_a.z, a_a.w * sin(3.14159 * u)));
    p += fountain_turb(p, u_time);
    float bd = beads(u, a_b.x, 10.0, u_time, 30.0);
    float head = fract(u_time * a_b.y + a_b.z) * 1.4 - 0.2;
    float I = a_b.w * (0.05 + 0.7 * bd + 1.1 * pulse(u, head, 0.03));
    I *= (0.08 + 0.92 * smoothstep(0.0, 0.08, u)) * (1.0 - 0.7 * smoothstep(0.85, 1.0, u));
    emit_r(p, 2.1 * (0.85 + 0.5 * bd), WHITE * I, 0.0);
}
"""

SPARK_VS = COMMON + """
in vec4 a_pos;     // xyz 位置, w 相位
in vec4 a_prm;     // x 频率, y 大小, z 亮度, w 形状
void main() {
    vec3 p = beat(a_pos.xyz);
    p += fountain_turb(p, u_time);
    float tw = pow(0.5 + 0.5 * sin(a_pos.w * 7.0 + u_time * a_prm.x), 3.0);
    emit_r(p, a_prm.y, WHITE * a_prm.z * (0.5 + 3.5 * tw), a_prm.w);
}
"""

WAVE_VS = COMMON + """
in float a_u;
in vec4 a_a;       // x 方向, y 振幅, z 峰1位置, w 峰1宽
in vec4 a_b;       // x 峰2位置, y 峰2宽, z 峰2高, w 纵深
in vec4 a_c;       // x 相位, y 束内偏移, z 流动偏移, w 亮度
void main() {
    float u = a_u;
    vec3 p = wave(a_a, a_b, a_c, u, u_time);
    float bd = beads(u, a_c.z, 22.0, u_time, 70.0);
    float head = fract(u_time * 0.16 + a_c.z) * 1.4 - 0.2;
    float I = a_c.w * (0.05 + 0.6 * bd + 1.0 * pulse(u, head, 0.03));
    I *= smoothstep(0.0, 0.05, u) * (1.0 - smoothstep(0.65, 1.0, u));
    emit_r(p, 2.0 * (0.85 + 0.5 * bd), WHITE * I, 0.0);
}
"""

# 从水柱上脱离的水滴: 记住它离开水柱的时刻和位置, 之后按抛物线运动
DROP_VS = COMMON + """
in vec4 a_end;
in vec4 a_ctl;
in vec4 a_d;       // x 脱离位置 u0, y 种子, z 寿命, w 初速度
void main() {
    float T = a_d.z;
    float ph = fract(u_time / T + a_d.y);
    float age = ph * T;
    float te = u_time - age;                                   // 脱离时刻
    vec3 p0 = jet(a_end, a_ctl, a_d.x, te);
    vec3 tg = normalize(p0 - jet(a_end, a_ctl, a_d.x - 0.03, te) + vec3(1e-4));
    vec3 outw = normalize(vec3(p0.x, p0.y - 6.0, p0.z) + vec3(1e-4));
    vec3 v = tg * a_d.w + outw * 1.3 + rnd3(a_d.y) * 1.8;
    vec3 p = p0 + v * age + vec3(0.0, -4.9, 0.0) * age * age;
    float s = h13(vec3(a_d.y * 33.1, 7.7, 8.8));
    float fade = smoothstep(0.0, 0.05, ph) * (1.0 - smoothstep(0.6, 1.0, ph)) * step(0.0, p.y);
    float big = step(0.92, s);
    emit_r(p, mix(1.7, 2.7, s) + big * 4.5, WHITE * fade * (0.9 + big * 0.5), big);
}
"""

WDROP_VS = COMMON + """
in vec4 a_a;
in vec4 a_b;
in vec4 a_c;
in vec4 a_d;       // x 脱离位置 u0, y 种子, z 寿命, w 初速度
void main() {
    float T = a_d.z;
    float ph = fract(u_time / T + a_d.y);
    float age = ph * T;
    float te = u_time - age;
    vec3 p0 = wave(a_a, a_b, a_c, a_d.x, te);
    vec3 tg = normalize(wave(a_a, a_b, a_c, a_d.x + 0.01, te) - p0 + vec3(1e-4));
    vec3 v = tg * a_d.w + vec3(0.0, 1.8, 0.0) + rnd3(a_d.y) * 2.0;
    vec3 p = p0 + v * age + vec3(0.0, -4.9, 0.0) * age * age;
    float s = h13(vec3(a_d.y * 21.3, 1.1, 9.9));
    float fade = smoothstep(0.0, 0.05, ph) * (1.0 - smoothstep(0.6, 1.0, ph)) * step(0.0, p.y);
    float big = step(0.94, s);
    emit_r(p, mix(1.7, 2.5, s) + big * 4.0, WHITE * fade * (0.6 + big * 0.4), big);
}
"""

SPLASH_VS = COMMON + """
in vec4 a_s;       // x 种子, y 寿命, z 上抛速度, w 外溅速度
void main() {
    float T = a_s.y;
    float ph = fract(u_time / T + a_s.x);
    float age = ph * T;
    float ang = a_s.x * 6.2831853 * 37.0;
    vec3 dir = vec3(cos(ang), 0.0, sin(ang));
    vec3 p0 = dir * h13(vec3(a_s.x * 71.0, 2.0, 3.0)) * 0.7;
    vec3 p = p0 + (dir * a_s.w + vec3(0.0, a_s.z, 0.0)) * age + vec3(0.0, -4.9, 0.0) * age * age;
    float s = h13(vec3(a_s.x * 11.0, 5.0, 1.0));
    float fade = smoothstep(0.0, 0.04, ph) * (1.0 - smoothstep(0.7, 1.0, ph)) * step(0.0, p.y);
    emit_r(p, mix(1.7, 3.0, s), WHITE * fade * 1.1, 0.0);
}
"""

# 水面: 极坐标网格上的点, 亮度 = 扩散涟漪 + 闪烁波光
RIPPLE_VS = COMMON + """
in vec4 a_g;       // x 半径, y 角度, z 种子, w 大小
void main() {
    float r = a_g.x, th = a_g.y;
    vec3 p = vec3(sin(th) * r, 0.0, cos(th) * r);
    float n = vnoise(vec3(p.x * 0.35, p.z * 0.35, u_time * 0.25));
    float ph = r * 1.5 - u_time * 2.4 + n * 2.5;
    float ring = pow(0.5 + 0.5 * sin(ph), 8.0);
    float gl = pow(vnoise(vec3(p.x * 2.2, p.z * 2.2, u_time * 1.4)), 7.0) * 10.0;
    float fall = exp(-r * 0.07);
    float front = 0.25 + 0.75 * smoothstep(-0.4, 1.0, cos(th));      // 靠近相机一侧反光更强
    p.y = 0.04 * sin(ph);
    emit(p, a_g.w, WHITE * (ring * 0.6 + gl) * fall * front * 0.22, 0.0);
}
"""

FAN_VS = COMMON + """
in float a_u;
in vec4 a_a;       // x 角度, y 长度, z 相位, w 亮度
void main() {
    float u = a_u;
    float r = u * a_a.y;
    float ang = a_a.x + 0.02 * sin(r * 0.8 - u_time * 1.6 + a_a.z);
    vec3 p = vec3(sin(ang) * r, 0.03, cos(ang) * r);
    p.xz += flow3(vec3(p.x * 0.3, p.z * 0.3, u_time * 0.5)).xz * 0.6 * u;
    float head = fract(u_time * 0.22 + a_a.z) * 1.4 - 0.2;
    float I = a_a.w * exp(-u * 2.2) * (0.15 + 1.0 * pulse(u, head, 0.05));
    emit(p, 2.0, WHITE * I * 0.7, 0.0);
}
"""

BOKEH_VS = COMMON + """
in vec4 a_pos;     // xyz, w 相位
in vec4 a_col;     // rgb 颜色*亮度, w 大小
in vec2 a_mv;      // x 上升速度, y 上升范围 (0 = 不动)
void main() {
    vec3 p = a_pos.xyz;
    if (a_mv.y > 0.0) {
        p.y = mod(p.y + u_time * a_mv.x, a_mv.y);
        p.x += 0.6 * sin(a_pos.w + u_time * 0.3);
    }
    float tw = 0.35 + 0.65 * pow(0.5 + 0.5 * sin(a_pos.w * 5.0 + u_time * 1.3), 2.0);
    float fade = a_mv.y > 0.0 ? sin(3.14159 * p.y / a_mv.y) : 1.0;
    emit(p, a_col.w, a_col.rgb * tw * fade, 1.0);
}
"""


# ------------------------------------------------------------------ 几何数据
def heart_np(t):
    s = np.sin(t)
    return 16 * s ** 3 * S, (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t) + 17) * S


def dome_z(k, cx, sign):
    """爱心内部点的厚度: 越靠中间越鼓"""
    return sign * 3.0 * np.sqrt(np.clip(1 - k ** 2, 0, 1)) * np.clip(np.abs(cx) / 5.0, 0.35, 1.0)


def f4(*cols):
    return np.stack(cols, 1).astype(np.float32)


def build_fountain(n=1400):
    side = rng.choice([-1.0, 1.0], n)
    tau = np.pi * (0.22 + 0.78 * rng.random(n) ** 0.7)
    cx, cy = heart_np(np.pi - side * tau)
    k = rng.random(n) ** 0.22
    ex, ey = cx * k, cy * (0.55 + 0.45 * k)
    ez = dome_z(k, cx, rng.choice([-1.0, 1.0], n))
    a_end = f4(ex, ey, ez, rng.random(n) * 10)
    a_ctl = f4(ex * rng.uniform(0.0, 0.25, n), ey * rng.uniform(0.45, 0.75, n), ez * 0.2, rng.uniform(0.22, 0.45, n))
    a_misc = f4(rng.uniform(0.6, 1.25, n), rng.uniform(1.9, 2.7, n), rng.random(n), np.zeros(n))
    return np.hstack([a_end, a_ctl, a_misc])


def build_contour(n=360):
    side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    a = f4(side, np.pi * rng.uniform(0.7, 1.0, n), rng.uniform(0.95, 1.04, n), rng.normal(0, 0.5, n))
    b = f4(rng.random(n) * 10, rng.uniform(0.25, 0.4, n), rng.random(n), rng.uniform(0.6, 1.2, n))
    return np.hstack([a, b])


def build_sparks(n=40000):
    # 拒绝采样: 上半部 (两个心房) 更密; 一部分光点溢出轮廓, 让边缘毛茸茸的
    t = rng.uniform(0, 2 * np.pi, n * 3)
    k = rng.random(n * 3) ** 0.3
    spill = rng.random(n * 3) < 0.14
    k = np.where(spill, 1.0 + np.abs(rng.normal(0, 0.06, n * 3)), k)
    cx, cy = heart_np(t)
    x, y = cx * k, cy * (0.55 + 0.45 * k)
    keep = rng.random(n * 3) < (y / 14.5) ** 1.3
    x, y, k, cx = x[keep][:n], y[keep][:n], k[keep][:n], cx[keep][:n]
    n = x.size
    z = dome_z(k, cx, rng.choice([-1.0, 1.0], n))
    x, y, z = x + rng.normal(0, 0.12, n), y + rng.normal(0, 0.12, n), z + rng.normal(0, 0.12, n)
    big = rng.random(n) < 0.10
    size = np.where(big, rng.uniform(4.5, 11.0, n), rng.uniform(1.6, 3.0, n))
    bright = np.where(big, rng.uniform(0.8, 2.0, n), rng.uniform(0.6, 2.2, n))
    pos = f4(x, y, z, rng.uniform(0, 2 * np.pi, n))
    prm = f4(rng.uniform(1.0, 4.0, n), size, bright, big.astype(float))
    return np.hstack([pos, prm])


def build_waves(bundles=40, per=28):
    rows = []
    for b in range(bundles):
        side = 1.0 if b % 2 == 0 else -1.0
        amp = rng.uniform(1.0, 9.5) * (1.0 if rng.random() < 0.7 else 0.4)
        c1, s1 = rng.uniform(0.17, 0.34), rng.uniform(0.05, 0.10)
        c2, s2, a2 = rng.uniform(0.45, 0.80), rng.uniform(0.06, 0.14), rng.uniform(0.15, 0.7)
        zb, ph = rng.uniform(-14, 9), rng.uniform(0, 2 * np.pi)
        bright = rng.uniform(0.5, 1.1)
        for j in range(per):
            off = (j - per / 2) * 0.045
            rows.append([side, amp * (1 + 0.02 * (j - per / 2)), c1, s1,
                         c2, s2, a2, zb,
                         ph + 0.015 * j, off, rng.random(), bright * rng.uniform(0.6, 1.2)])
    return np.array(rows, np.float32)


def build_drops(fountain, n=18000):
    """从水柱上脱离的水滴: 复制所属水柱的参数, 大多在水柱末端脱离"""
    idx = rng.integers(0, len(fountain), n)
    d = f4(1.0 - 0.5 * rng.random(n) ** 2, rng.random(n), rng.uniform(0.7, 1.9, n), rng.uniform(1.5, 5.5, n))
    return np.hstack([fountain[idx, :8], d])


def build_wave_drops(waves, n=7000):
    """从波浪浪尖飞溅出的水滴"""
    idx = rng.integers(0, len(waves), n)
    w = waves[idx]
    u0 = np.clip(w[:, 2] + rng.normal(0, 1, n) * w[:, 3] * 1.2, 0.05, 0.95)   # 主峰附近
    d = f4(u0, rng.random(n), rng.uniform(0.6, 1.6, n), rng.uniform(1.0, 6.0, n))
    return np.hstack([w, d])


def build_splash(n=7000):
    return f4(rng.random(n), rng.uniform(0.5, 1.3, n), rng.uniform(1.5, 5.5, n), rng.uniform(0.4, 3.5, n))


def build_ripples(rings=420):
    rows = []
    for r in 0.6 + 40 * (np.arange(rings) / rings) ** 1.6:
        m = int(60 + 26 * r)
        rows.append(np.stack([r + rng.normal(0, 0.05, m), rng.uniform(0, 2 * np.pi, m),
                              rng.random(m), rng.uniform(1.6, 2.4, m)], 1))
    return np.vstack(rows).astype(np.float32)


def build_fan(n=260):
    ang = np.radians(rng.uniform(-80, 80, n))
    return f4(ang, rng.uniform(14, 34, n), rng.uniform(0, 2 * np.pi, n), rng.uniform(0.3, 1.0, n))


def build_bokeh():
    # 水面光斑
    n = 7000
    x = rng.normal(0, 1, n) * rng.choice([6, 16, 30], n, p=[0.35, 0.4, 0.25])
    z = rng.uniform(-25, 23, n)
    pal = np.array([[0.80, 0.90, 1.00], [1.00, 0.72, 0.42], [0.50, 0.78, 1.00], [1.0, 0.88, 0.7]])
    col = pal[rng.choice(4, n, p=[0.5, 0.25, 0.15, 0.1])]
    near_axis = np.exp(-np.abs(x) / 14.0)
    bright = rng.uniform(0.2, 1.0, n) ** 2 * (0.5 + 2.5 * near_axis) * (1.0 + 2.0 * np.clip(z / 20.0, 0, 1))
    floor = np.hstack([f4(x, np.full(n, 0.05), z, rng.uniform(0, 2 * np.pi, n)),
                       np.hstack([col * bright[:, None], rng.uniform(1.8, 3.6, n)[:, None]]).astype(np.float32),
                       np.zeros((n, 2), np.float32)])
    # 漂浮微尘 (缓缓上升)
    m = 5000
    air = np.hstack([f4(rng.uniform(-32, 32, m), rng.uniform(0, 26, m), rng.uniform(-24, 20, m), rng.uniform(0, 2 * np.pi, m)),
                     np.hstack([np.tile([[0.8, 0.9, 1.0]], (m, 1)) * rng.uniform(0.2, 1.4, (m, 1)) ** 2,
                                rng.uniform(1.6, 2.6, (m, 1))]).astype(np.float32),
                     f4(rng.uniform(0.3, 0.9, m), np.full(m, 26.0))])
    return np.vstack([floor, air]).astype(np.float32)


# ------------------------------------------------------------------ 场景
class HeartScene:
    def __init__(self, eng):
        self.eng = eng
        ctx = eng.ctx
        prog = lambda vs: ctx.program(vertex_shader=vs, fragment_shader=glfx.POINT_FS)
        self.p_fountain, self.p_contour, self.p_spark = prog(FOUNTAIN_VS), prog(CONTOUR_VS), prog(SPARK_VS)
        self.p_wave, self.p_fan, self.p_bokeh = prog(WAVE_VS), prog(FAN_VS), prog(BOKEH_VS)
        self.p_drop, self.p_wdrop, self.p_splash = prog(DROP_VS), prog(WDROP_VS), prog(SPLASH_VS)
        self.p_ripple = prog(RIPPLE_VS)

        def line_vao(p, inst, samples, fmt, names):
            u = ctx.buffer(np.linspace(0, 1, samples, dtype=np.float32).tobytes())
            vao = ctx.vertex_array(p, [(u, "f", "a_u"), (ctx.buffer(inst.tobytes()), fmt + "/i", *names)])
            return vao, len(inst)

        def point_vao(p, data, fmt, names):
            return ctx.vertex_array(p, [(ctx.buffer(np.ascontiguousarray(data, np.float32).tobytes()), fmt, *names)]), len(data)

        fountain, waves = build_fountain(), build_waves()
        self.fountain = line_vao(self.p_fountain, fountain, 700, "4f 4f 4f", ["a_end", "a_ctl", "a_misc"])
        self.contour = line_vao(self.p_contour, build_contour(), 900, "4f 4f", ["a_a", "a_b"])
        self.waves = line_vao(self.p_wave, waves, 2400, "4f 4f 4f", ["a_a", "a_b", "a_c"])
        self.fan = line_vao(self.p_fan, build_fan(), 500, "4f", ["a_a"])
        self.sparks = point_vao(self.p_spark, build_sparks(), "4f 4f", ["a_pos", "a_prm"])
        self.drops = point_vao(self.p_drop, build_drops(fountain), "4f 4f 4f", ["a_end", "a_ctl", "a_d"])
        self.wdrops = point_vao(self.p_wdrop, build_wave_drops(waves), "4f 4f 4f 4f", ["a_a", "a_b", "a_c", "a_d"])
        self.splash = point_vao(self.p_splash, build_splash(), "4f", ["a_s"])
        self.ripples = point_vao(self.p_ripple, build_ripples(), "4f", ["a_g"])
        self.bokeh = point_vao(self.p_bokeh, build_bokeh(), "4f 4f 2f", ["a_pos", "a_col", "a_mv"])
        self.programs = [self.p_fountain, self.p_contour, self.p_spark, self.p_wave, self.p_fan, self.p_bokeh,
                         self.p_drop, self.p_wdrop, self.p_splash, self.p_ripple]

    @staticmethod
    def heartbeat(t):
        p = t % 1.15
        return 1.0 + 0.032 * (math.exp(-(p / 0.09) ** 2) + 0.55 * math.exp(-((p - 0.24) / 0.08) ** 2))

    def draw(self, t, dt):
        eng = self.eng
        t = t * SPEED                             # 场景时间变慢 (拖影仍按真实帧间隔 dt 计算)
        yaw = 0.20 * math.sin(t * 0.13)
        pitch = 0.11 + 0.03 * math.sin(t * 0.09)
        vp, eye, _, _ = eng.camera((0, CENTER_Y, 0), 46.0, yaw, pitch, fov=31)
        focus = float(np.linalg.norm(eye - np.array([0, 7, 0], np.float32)))
        uni = {"u_vp": glfx.mat_bytes(vp), "u_eye": tuple(map(float, eye)), "u_res": (eng.W, eng.H), "u_time": t,
               "u_focus": focus, "u_coc": 22.0, "u_beat": self.heartbeat(t), "u_refl": 0.16}

        eng.begin((0, 0, 0))
        eng.ctx.disable(moderngl.DEPTH_TEST)
        for mirror in (1.0, 0.0):                 # 先画倒影, 再画本体
            for p in self.programs:
                for k, v in {**uni, "u_mirror": mirror}.items():
                    if k in p:
                        if k == "u_vp":
                            p[k].write(v)
                        else:
                            p[k].value = v
            for vao, n in (self.fountain, self.contour, self.waves):
                vao.render(moderngl.POINTS, instances=n)
            for vao, n in (self.sparks, self.drops, self.wdrops, self.splash):
                vao.render(moderngl.POINTS)
        self.ripples[0].render(moderngl.POINTS)
        self.fan[0].render(moderngl.POINTS, instances=self.fan[1])
        self.bokeh[0].render(moderngl.POINTS)
        eng.post(exposure=0.78, bloom=0.04, vignette=0.55, t=t, trail=0.035, dt=dt,
                 streak=0.2, streak_threshold=6.0, streak_tint=(0.7, 0.85, 1.0))


if __name__ == "__main__":
    glfx.run(HeartScene, "Heart Flow")
