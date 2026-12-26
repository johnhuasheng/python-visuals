"""
glfx —— 小型 GPU 粒子渲染引擎 (两个特效共用)
=============================================
依赖: pip install numpy moderngl glfw opencv-python   (导出视频还需要 ffmpeg)

提供:
  * 窗口 / OpenGL 上下文 (glfw + moderngl)
  * HDR 画布 (16 位浮点, 亮度可以远超 1, 叠加上百万粒子也不会"爆")
  * 物理感辉光 bloom: 6 级降采样 + 上采样 (和游戏引擎同款做法)
  * ACES 电影色调映射 + 暗角 + 抖动去色带
  * 粒子着色器公共部分: 软光点 / 散景光斑 / 景深 (离焦越远光斑越大)
  * 鼠标拖动旋转视角, 滚轮缩放, 截图, 暂停, 导出 mp4
"""
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import glfw
import moderngl

# ---------------------------------------------------------------- 矩阵工具
def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    return np.array([
        [f / aspect, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
        [0, 0, -1, 0]], np.float32)


def look_at(eye, target, roll=0.0):
    eye = np.asarray(eye, np.float32)
    z = eye - np.asarray(target, np.float32)
    z /= np.linalg.norm(z)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        x, y = c * x + s * y, -s * x + c * y
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = x, y, z
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def mat_bytes(m):
    """numpy 行主序矩阵 -> GLSL 列主序字节"""
    return np.ascontiguousarray(m.T, dtype=np.float32).tobytes()


# ---------------------------------------------------------------- 粒子着色器公共代码
POINT_VS_HEADER = """
#version 330
uniform mat4 u_vp;
uniform vec3 u_eye;
uniform vec2 u_res;
uniform float u_time;
uniform float u_focus;   // 对焦距离 (世界单位)
uniform float u_coc;     // 景深强度 (像素)
out vec3 v_col;
out float v_shape;

// 发射一个光点:  p 世界坐标, size 像素(按 1080p 计), col 峰值亮度(HDR), shape 0=柔光点 1=散景光斑
void emit(vec3 p, float size, vec3 col, float shape) {
    vec4 c = u_vp * vec4(p, 1.0);
    gl_Position = c;
    if (c.w <= 0.05) { gl_PointSize = 0.0; v_col = vec3(0.0); v_shape = 0.0; return; }
    float k = u_res.y / 1080.0;
    float s = max(size * k, 1.6);
    float coc = u_coc * k * abs(1.0 - u_focus / c.w);
    float ps = sqrt(s * s + coc * coc);
    gl_PointSize = ps;
    v_col = col * (s * s) / (ps * ps);          // 光斑变大时总能量不变
    v_shape = max(shape, smoothstep(2.5, 9.0, coc));
}
float hash11(float n) { return fract(sin(n * 127.1) * 43758.5453); }
"""

POINT_FS = """
#version 330
in vec3 v_col;
in float v_shape;
out vec4 f;
void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;
    float soft = exp(-r2 * 3.5);
    float r = sqrt(r2);
    float disc = smoothstep(1.0, 0.80, r) * (0.62 + 0.38 * r2 * r2) * 0.42;   // 边缘略亮的镜头光斑
    f = vec4(v_col * mix(soft, disc, v_shape), 1.0);
}
"""

FULLSCREEN_VS = """
#version 330
out vec2 v_uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

_DOWN_FS = """
#version 330
uniform sampler2D src;
uniform vec2 texel;
in vec2 v_uv;
out vec4 f;
void main() {   // 13 点降采样 (Call of Duty: AW 方案), 抗闪烁
    vec2 t = texel;
    vec3 a = texture(src, v_uv + t * vec2(-2, 2)).rgb, b = texture(src, v_uv + t * vec2(0, 2)).rgb, c = texture(src, v_uv + t * vec2(2, 2)).rgb;
    vec3 d = texture(src, v_uv + t * vec2(-2, 0)).rgb, e = texture(src, v_uv).rgb,                  g = texture(src, v_uv + t * vec2(2, 0)).rgb;
    vec3 h = texture(src, v_uv + t * vec2(-2, -2)).rgb, i = texture(src, v_uv + t * vec2(0, -2)).rgb, j = texture(src, v_uv + t * vec2(2, -2)).rgb;
    vec3 k = texture(src, v_uv + t * vec2(-1, 1)).rgb, l = texture(src, v_uv + t * vec2(1, 1)).rgb;
    vec3 m = texture(src, v_uv + t * vec2(-1, -1)).rgb, n = texture(src, v_uv + t * vec2(1, -1)).rgb;
    vec3 o = e * 0.125 + (a + c + h + j) * 0.03125 + (b + d + g + i) * 0.0625 + (k + l + m + n) * 0.125;
    o = min(o, vec3(6e4));
    if (any(isnan(o))) o = vec3(0.0);          // 防止个别坏像素被辉光扩散成一大片
    f = vec4(o, 1.0);
}
"""

_UP_FS = """
#version 330
uniform sampler2D src;
uniform vec2 texel;
uniform float radius;
in vec2 v_uv;
out vec4 f;
void main() {   // 3x3 帐篷滤波上采样
    vec2 t = texel * radius;
    vec3 s = texture(src, v_uv).rgb * 4.0;
    s += (texture(src, v_uv + vec2(-t.x, 0)).rgb + texture(src, v_uv + vec2(t.x, 0)).rgb
        + texture(src, v_uv + vec2(0, -t.y)).rgb + texture(src, v_uv + vec2(0, t.y)).rgb) * 2.0;
    s += texture(src, v_uv + vec2(-t.x, -t.y)).rgb + texture(src, v_uv + vec2(t.x, -t.y)).rgb
       + texture(src, v_uv + vec2(-t.x, t.y)).rgb + texture(src, v_uv + vec2(t.x, t.y)).rgb;
    f = vec4(s / 16.0, 1.0);
}
"""

_COMPOSITE_FS = """
#version 330
uniform sampler2D hdr;
uniform sampler2D bloom;
uniform sampler2D streak;
uniform float exposure;
uniform float bloom_strength;
uniform float streak_strength;
uniform vec3 streak_tint;
uniform float vignette;
uniform float u_time;
uniform vec3 tint;
in vec2 v_uv;
out vec4 f;
vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
void main() {
    vec3 c = texture(hdr, v_uv).rgb + texture(bloom, v_uv).rgb * bloom_strength
           + texture(streak, v_uv).rgb * streak_strength * streak_tint;
    c *= exposure * tint;
    c = aces(c);
    vec2 q = v_uv - 0.5;
    c *= 1.0 - vignette * dot(q, q) * 1.6;
    c = pow(c, vec3(1.0 / 2.2));
    float n = fract(sin(dot(gl_FragCoord.xy + u_time, vec2(12.9898, 78.233))) * 43758.5453);
    c += (n - 0.5) / 255.0;                      // 抖动, 消除暗部色带
    f = vec4(c, 1.0);
}
"""

_TRAIL_FS = """
#version 330
uniform sampler2D cur;
uniform sampler2D prev;
uniform float decay;
in vec2 v_uv;
out vec4 f;
void main() {   // 动态拖影: 取 "当前帧" 和 "衰减后的上一帧" 的较亮者, 静止物体亮度不变, 运动物体留下拖尾
    f = vec4(max(texture(cur, v_uv).rgb, texture(prev, v_uv).rgb * decay), 1.0);
}
"""

_STREAK_PRE_FS = """
#version 330
uniform sampler2D src;
uniform vec2 texel;
uniform float threshold;
in vec2 v_uv;
out vec4 f;
void main() {   // 只保留最亮的部分, 横向 4 合 1
    vec3 c = vec3(0.0);
    for (int i = -2; i < 2; i++) c += texture(src, v_uv + vec2((float(i) + 0.5) * texel.x, 0.0)).rgb;
    c *= 0.25;
    float l = max(max(c.r, c.g), c.b);
    f = vec4(c * max(l - threshold, 0.0) / max(l, 1e-4), 1.0);
}
"""

_STREAK_BLUR_FS = """
#version 330
uniform sampler2D src;
uniform vec2 texel;
uniform float stride;
in vec2 v_uv;
out vec4 f;
void main() {   // 只沿水平方向模糊 -> 电影镜头式的横向光晕
    vec3 s = vec3(0.0);
    float ws = 0.0;
    for (int i = -8; i <= 8; i++) {
        float w = exp(-abs(float(i)) * 0.22);
        s += texture(src, v_uv + vec2(float(i) * stride * texel.x, 0.0)).rgb * w;
        ws += w;
    }
    f = vec4(s / ws, 1.0);
}
"""


# ---------------------------------------------------------------- 引擎
class Engine:
    def __init__(self, title, render_size=(1920, 1080), window_size=(1600, 900), visible=True, vsync=True, msaa=0):
        if not glfw.init():
            raise RuntimeError("glfw 初始化失败")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.VISIBLE, visible)
        self.title = title
        self.win = glfw.create_window(window_size[0], window_size[1], title, None, None)
        if not self.win:
            raise RuntimeError("创建窗口失败 (显卡需要支持 OpenGL 3.3)")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1 if vsync else 0)
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)

        self.W, self.H = render_size
        ctx = self.ctx
        self.hdr_tex = ctx.texture((self.W, self.H), 4, dtype="f2")
        self.hdr_tex.repeat_x = self.hdr_tex.repeat_y = False
        self.depth = ctx.depth_renderbuffer((self.W, self.H))
        self.hdr_fbo = ctx.framebuffer([self.hdr_tex], self.depth)
        # 可选多重采样抗锯齿: 场景先画进 MSAA 缓冲, 后期前再解析到 hdr_tex
        self.msaa_fbo = None
        if msaa:
            self.msaa_fbo = ctx.framebuffer(
                [ctx.renderbuffer((self.W, self.H), 4, samples=msaa, dtype="f2")],
                ctx.depth_renderbuffer((self.W, self.H), samples=msaa))
            self.hdr_color_fbo = ctx.framebuffer([self.hdr_tex])
        self.scene_fbo = self.msaa_fbo or self.hdr_fbo

        # bloom 金字塔
        self.mips, self.mip_fbos = [], []
        w, h = self.W, self.H
        for _ in range(7):
            w, h = max(w // 2, 1), max(h // 2, 1)
            t = ctx.texture((w, h), 4, dtype="f2")
            t.repeat_x = t.repeat_y = False
            self.mips.append(t)
            self.mip_fbos.append(ctx.framebuffer([t]))
        self.p_down = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=_DOWN_FS)
        self.p_up = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=_UP_FS)
        self.p_comp = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=_COMPOSITE_FS)
        self.vao_down = ctx.vertex_array(self.p_down, [])
        self.vao_up = ctx.vertex_array(self.p_up, [])
        self.vao_comp = ctx.vertex_array(self.p_comp, [])

        self.out_tex = ctx.texture((self.W, self.H), 3)
        self.out_fbo = ctx.framebuffer([self.out_tex])

        # 动态拖影 (两张纹理来回切换)
        self.trail_tex, self.trail_fbo = [], []
        for _ in range(2):
            t = ctx.texture((self.W, self.H), 4, dtype="f2")
            t.repeat_x = t.repeat_y = False
            self.trail_tex.append(t)
            self.trail_fbo.append(ctx.framebuffer([t]))
        self._ti = 0
        self._trail_fresh = True
        self.p_trail = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=_TRAIL_FS)
        self.vao_trail = ctx.vertex_array(self.p_trail, [])

        # 横向光晕 (1/4 宽, 1/2 高)
        self.streak_tex, self.streak_fbo = [], []
        for _ in range(2):
            t = ctx.texture((self.W // 4, self.H // 2), 4, dtype="f2")
            t.repeat_x = t.repeat_y = False
            self.streak_tex.append(t)
            self.streak_fbo.append(ctx.framebuffer([t]))
        self.p_spre = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=_STREAK_PRE_FS)
        self.p_sblur = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=_STREAK_BLUR_FS)
        self.vao_spre = ctx.vertex_array(self.p_spre, [])
        self.vao_sblur = ctx.vertex_array(self.p_sblur, [])

        # 交互状态
        self.user = {"yaw": 0.0, "pitch": 0.0, "zoom": 1.0}
        self._drag = None
        self.paused = False
        glfw.set_mouse_button_callback(self.win, self._on_button)
        glfw.set_cursor_pos_callback(self.win, self._on_move)
        glfw.set_scroll_callback(self.win, self._on_scroll)
        glfw.set_key_callback(self.win, self._on_key)
        self._shot = False

        # 代码编辑器叠加层 (可选, 见 codeview.py)
        self.overlay = None
        self.final_tex = ctx.texture((self.W, self.H), 3)
        self.final_fbo = ctx.framebuffer([self.final_tex])
        self.display_tex, self.display_fbo = self.out_tex, self.out_fbo

    def finish(self, t, dt):
        """每帧最后调用: 有代码叠加层时把特效合成到代码编辑器上"""
        if self.overlay is not None:
            self.ctx.disable(moderngl.BLEND)
            self.overlay.render(self.out_tex, self.final_fbo, t, dt)
            self.display_tex, self.display_fbo = self.final_tex, self.final_fbo
        else:
            self.display_tex, self.display_fbo = self.out_tex, self.out_fbo

    # ---------- 输入 ----------
    def _on_button(self, win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            self._drag = glfw.get_cursor_pos(win) if action == glfw.PRESS else None

    def _on_move(self, win, x, y):
        if self._drag:
            dx, dy = x - self._drag[0], y - self._drag[1]
            self.user["yaw"] -= dx * 0.005
            self.user["pitch"] = float(np.clip(self.user["pitch"] + dy * 0.004, -1.2, 1.2))
            self._drag = (x, y)

    def _on_scroll(self, win, dx, dy):
        self.user["zoom"] = float(np.clip(self.user["zoom"] * (0.92 ** dy), 0.3, 3.0))

    def _on_key(self, win, key, sc, action, mods):
        if action != glfw.PRESS:
            return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_S:
            self._shot = True
        elif key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_R:
            self.user.update(yaw=0.0, pitch=0.0, zoom=1.0)
        elif key == glfw.KEY_C and self.overlay is not None:
            self.overlay.enabled = not self.overlay.enabled

    # ---------- 相机 ----------
    def camera(self, target, dist, yaw, pitch, roll=0.0, fov=35.0, near=0.1, far=500.0):
        """轨道相机 (自动叠加鼠标拖动的偏移), 返回 (vp矩阵, 相机位置, view, proj)"""
        yaw += self.user["yaw"]
        pitch = float(np.clip(pitch + self.user["pitch"], -1.45, 1.45))
        dist *= self.user["zoom"]
        target = np.asarray(target, np.float32)
        eye = target + dist * np.array([math.cos(pitch) * math.sin(yaw), math.sin(pitch),
                                        math.cos(pitch) * math.cos(yaw)], np.float32)
        view = look_at(eye, target, roll)
        proj = perspective(fov, self.W / self.H, near, far)
        return proj @ view, eye, view, proj

    # ---------- 后期 ----------
    def post(self, exposure=1.0, bloom=0.6, vignette=0.6, tint=(1, 1, 1), t=0.0, radius=1.0,
             trail=0.0, dt=1 / 60, streak=0.0, streak_threshold=3.0, streak_tint=(0.55, 0.75, 1.0)):
        """trail: 拖影时长 (秒, 0=关闭);  streak: 横向光晕强度 (0=关闭)"""
        ctx = self.ctx
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        if self.msaa_fbo is not None:
            self.ctx.copy_framebuffer(self.hdr_color_fbo, self.msaa_fbo)
        hdr = self.hdr_tex
        if trail > 0:
            cur, prev = self._ti, 1 - self._ti
            self.trail_fbo[cur].use()
            self.hdr_tex.use(0)
            self.trail_tex[prev].use(1)
            self.p_trail["cur"], self.p_trail["prev"] = 0, 1
            self.p_trail["decay"] = 0.0 if self._trail_fresh else math.exp(-max(dt, 1e-4) / trail)
            self.vao_trail.render(moderngl.TRIANGLES, vertices=3)
            self._trail_fresh = False
            hdr = self.trail_tex[cur]
            self._ti = prev

        # 横向光晕
        sw, sh = self.streak_tex[0].size
        self.streak_fbo[0].use()
        hdr.use(0)
        self.p_spre["src"] = 0
        self.p_spre["texel"] = (1.0 / self.W, 1.0 / self.H)
        self.p_spre["threshold"] = streak_threshold
        self.vao_spre.render(moderngl.TRIANGLES, vertices=3)
        a, b = 0, 1
        for stride in (1.0, 5.0, 25.0):
            self.streak_fbo[b].use()
            self.streak_tex[a].use(0)
            self.p_sblur["src"] = 0
            self.p_sblur["texel"] = (1.0 / sw, 1.0 / sh)
            self.p_sblur["stride"] = stride
            self.vao_sblur.render(moderngl.TRIANGLES, vertices=3)
            a, b = b, a
        streak_result = self.streak_tex[a]

        src = hdr
        for t_, fbo in zip(self.mips, self.mip_fbos):
            fbo.use()
            src.use(0)
            self.p_down["src"] = 0
            self.p_down["texel"] = (1.0 / src.width, 1.0 / src.height)
            self.vao_down.render(moderngl.TRIANGLES, vertices=3)
            src = t_
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        for i in range(len(self.mips) - 1, 0, -1):
            self.mip_fbos[i - 1].use()
            self.mips[i].use(0)
            self.p_up["src"] = 0
            self.p_up["texel"] = (1.0 / self.mips[i].width, 1.0 / self.mips[i].height)
            self.p_up["radius"] = radius
            self.vao_up.render(moderngl.TRIANGLES, vertices=3)
        ctx.disable(moderngl.BLEND)
        self.out_fbo.use()
        hdr.use(0)
        self.mips[0].use(1)
        streak_result.use(2)
        p = self.p_comp
        p["hdr"], p["bloom"], p["streak"] = 0, 1, 2
        p["streak_strength"], p["streak_tint"] = streak, tuple(streak_tint)
        p["exposure"], p["bloom_strength"], p["vignette"] = exposure, bloom, vignette
        p["tint"], p["u_time"] = tuple(tint), float(t % 100)
        self.vao_comp.render(moderngl.TRIANGLES, vertices=3)

    def begin(self, clear=(0, 0, 0)):
        self.scene_fbo.use()
        self.ctx.clear(*clear, 1.0, depth=1.0)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE

    def read_frame(self):
        """读回最终画面 -> numpy (H, W, 3) RGB, 上下已翻正"""
        data = self.display_fbo.read(components=3)
        return np.frombuffer(data, np.uint8).reshape(self.H, self.W, 3)[::-1]

    def present(self):
        fw, fh = glfw.get_framebuffer_size(self.win)
        if fw == 0 or fh == 0:          # 窗口最小化
            return
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, fw, fh)
        self._blit(fw, fh)              # 渲染分辨率 -> 窗口大小, 线性缩放
        glfw.swap_buffers(self.win)

    _blit_prog = None

    def _blit(self, fw, fh):
        if self._blit_prog is None:
            self._blit_prog = self.ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader="""
                #version 330
                uniform sampler2D t; in vec2 v_uv; out vec4 f;
                void main(){ f = texture(t, v_uv); }""")
            self._blit_vao = self.ctx.vertex_array(self._blit_prog, [])
        self.display_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.display_tex.use(0)
        self._blit_prog["t"] = 0
        self._blit_vao.render(moderngl.TRIANGLES, vertices=3)


def save_png(path, rgb):
    try:
        import cv2
        cv2.imwrite(path, rgb[..., ::-1])
    except ImportError:
        from PIL import Image
        Image.fromarray(rgb).save(path)
    print("已保存", path)


def run(scene_cls, title, argv=None):
    """通用入口: 实时窗口 / 导出视频 / 单帧截图"""
    import argparse
    ap = argparse.ArgumentParser(description=title)
    ap.add_argument("--save", help="导出 mp4, 例如 out.mp4")
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--res", default="1920x1080", help="渲染分辨率, 例如 1920x1080 / 3840x2160")
    ap.add_argument("--shot", help="只渲染一帧并保存 png")
    ap.add_argument("--t", type=float, default=3.0, help="--shot 的时间点")
    ap.add_argument("--code", action="store_true", help="显示代码编辑器 (特效叠在自己的源代码上, 带打字动画)")
    ap.add_argument("--cps", type=float, default=40, help="打字速度 (字/秒)")
    ap.add_argument("--code-start", type=int, default=28, help="一开始已经写好的行数")
    args = ap.parse_args(argv)
    W, H = map(int, args.res.lower().split("x"))
    offline = bool(args.save or args.shot)
    eng = Engine(title, (W, H), visible=not offline, vsync=True, msaa=getattr(scene_cls, "MSAA", 0))
    scene = scene_cls(eng)

    if args.code or not offline:              # 实时窗口里随时可以按 C 打开代码
        try:
            from codeview import CodeOverlay
            src = os.path.abspath(sys.modules[scene_cls.__module__].__file__)
            layout = getattr(scene, "CODE_LAYOUT", {})
            eng.overlay = CodeOverlay(eng, src, cps=args.cps, start_line=args.code_start,
                                      effect_scale=layout.get("scale", 0.92),
                                      effect_center=layout.get("center", (0.6, 0.5)), enabled=args.code)
        except ImportError as e:
            print("代码叠加层不可用 (需要 pip install pillow pygments):", e)

    def frame(t, dt):
        scene.draw(t, dt)
        eng.finish(t, dt)

    if args.shot:
        for i in range(30, -1, -1):          # 先渲染前半秒, 让拖影成形
            frame(max(args.t - i / 60, 0.0), 1 / 60)
        save_png(args.shot, eng.read_frame())
        return

    if args.save:
        n = int(args.seconds * args.fps)
        ff = shutil.which("ffmpeg")
        if ff:
            proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                     "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
                                     "-c:v", "libx264", "-preset", "slow", "-crf", "19",
                                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.save],
                                    stdin=subprocess.PIPE)
            write = proc.stdin.write
        else:
            import cv2
            vw = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
            write = lambda b: vw.write(np.frombuffer(b, np.uint8).reshape(H, W, 3)[..., ::-1])
        t0 = time.perf_counter()
        for i in range(n):
            frame(i / args.fps, 1 / args.fps)
            write(np.ascontiguousarray(eng.read_frame()).tobytes())
            if i % 10 == 0 or i == n - 1:
                print(f"\r渲染 {i + 1}/{n}  ({(i + 1) / (time.perf_counter() - t0):.0f} 帧/秒)", end="")
        if ff:
            proc.stdin.close()
            proc.wait()
        else:
            vw.release()
        print("\n已保存", args.save)
        return

    print("鼠标左键拖动=旋转  滚轮=缩放  空格=暂停  R=复位  C=显示/隐藏代码  S=截图  Esc/Q=退出")
    t_sim, last = 0.0, time.perf_counter()
    frames, fps_t = 0, last
    while not glfw.window_should_close(eng.win):
        now = time.perf_counter()
        dt = min(now - last, 0.1)
        last = now
        if not eng.paused:
            t_sim += dt
        frame(t_sim, dt)
        if eng._shot:
            eng._shot = False
            save_png(f"shot_{int(time.time())}.png", eng.read_frame())
        eng.present()
        glfw.poll_events()
        frames += 1
        if now - fps_t > 1.0:
            glfw.set_window_title(eng.win, f"{title}   {frames / (now - fps_t):.0f} FPS")
            frames, fps_t = 0, now
    glfw.terminate()
