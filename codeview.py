"""
codeview —— 把特效自己的源代码画成 "PyCharm 深色编辑器", 特效叠在代码上面
==========================================================================
效果和抖音上那种 "代码 + 特效" 视频一样, 但不需要录屏, 也不需要剪辑:
  * 语法高亮 (pygments 解析 Python), 中文注释用微软雅黑, 英文用等宽字体
  * 行号、当前行高亮、闪烁光标、标签栏
  * 打字动画: 代码一个字一个字地敲出来, 自动向下滚动
  * 特效画面按 "发光叠加" 合成在代码上 (特效黑色的部分透明, 能看到下面的代码)

依赖: pip install pillow pygments
"""
import math
import os

import numpy as np
import moderngl
from PIL import Image, ImageDraw, ImageFont

# PyCharm 新版 UI 深色主题配色
BG = (30, 31, 34)
HEADER_BG = (43, 45, 48)
GUTTER_FG = (75, 80, 89)
TEXT = (188, 190, 196)
COLORS = {
    "Keyword": (207, 142, 109),
    "Name.Function": (86, 168, 245),
    "Name.Class": (86, 168, 245),
    "Name.Builtin.Pseudo": (148, 85, 141),     # self
    "Name.Builtin": (136, 136, 198),
    "Name.Decorator": (179, 174, 96),
    "Literal.String.Doc": (95, 130, 107),
    "Literal.String.Escape": (207, 142, 109),
    "Literal.String": (106, 171, 115),
    "Literal.Number": (42, 172, 184),
    "Comment": (122, 126, 133),
}

FONT_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
MONO_FONTS = ["JetBrainsMono-Regular.ttf", "CascadiaMono.ttf", "consola.ttf", "cour.ttf"]
CJK_FONTS = ["msyh.ttc", "simhei.ttf", "simsun.ttc"]


def _load_font(names, size):
    for n in names:
        p = os.path.join(FONT_DIR, n)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _color_of(ttype):
    s = str(ttype).replace("Token.", "")
    while s:
        if s in COLORS:
            return COLORS[s]
        s = s.rpartition(".")[0]
    return TEXT


def _is_cjk(ch):
    return ord(ch) > 0x2E7F


def _highlight(source):
    """-> 每一行一个 [(文字, 颜色), ...] 列表"""
    from pygments import lex
    from pygments.lexers import PythonLexer
    lines = [[]]
    for ttype, value in lex(source, PythonLexer()):
        col = _color_of(ttype)
        parts = value.split("\n")
        for i, part in enumerate(parts):
            if i > 0:
                lines.append([])
            if part:
                lines[-1].append((part.replace("\t", "    "), col))
    return lines


COMPOSITE_FS = """
#version 330
uniform sampler2D effect;
uniform sampler2D code;
uniform sampler2D header;
uniform vec2 u_res;
uniform vec2 code_size;
uniform float header_h;
uniform float scroll;
uniform float line_h;
uniform float cur_line;
uniform float cur_x;
uniform float gutter_w;
uniform float cursor_w;
uniform float blink;
uniform vec2 eff_center;
uniform float eff_scale;
uniform float show_code;
in vec2 v_uv;
out vec4 f;
const vec3 BG = vec3(30.0, 31.0, 34.0) / 255.0;
void main() {
    vec2 px = vec2(gl_FragCoord.x, u_res.y - gl_FragCoord.y);      // 以左上角为原点的像素坐标
    vec3 c = BG;
    if (px.y < header_h) {
        c = texelFetch(header, ivec2(px), 0).rgb;
    } else {
        float ty = px.y - header_h + scroll;
        float line = floor(ty / line_h);
        if (line == cur_line && px.x >= gutter_w) c = vec3(38.0, 40.0, 46.0) / 255.0;   // 当前行高亮
        if (px.x < code_size.x && ty < code_size.y) {
            bool typed = (px.x < gutter_w) ? (line <= cur_line) : (line < cur_line || (line == cur_line && px.x < cur_x));
            vec3 t = texelFetch(code, ivec2(px.x, ty), 0).rgb;
            if (typed) c = max(c, t);
        }
        if (line == cur_line && px.x >= cur_x && px.x < cur_x + cursor_w && blink > 0.5) c = vec3(0.81, 0.82, 0.84);
    }
    // 特效: 缩放平移后叠加, 黑色部分透明
    vec2 uv = gl_FragCoord.xy / u_res;
    vec2 euv = (uv - eff_center) / eff_scale + 0.5;
    vec3 e = (euv.x >= 0.0 && euv.x <= 1.0 && euv.y >= 0.0 && euv.y <= 1.0) ? texture(effect, euv).rgb : vec3(0.0);
    // 去掉灰底 + 边缘羽化, 让特效 "长" 在代码上, 看不出方框
    vec2 em = smoothstep(vec2(0.0), vec2(0.10, 0.12), euv) * smoothstep(vec2(0.0), vec2(0.10, 0.12), 1.0 - euv);
    e = max(e - 0.035, 0.0) / 0.965 * em.x * em.y;
    float a = clamp(max(max(e.r, e.g), e.b) * 1.4, 0.0, 1.0);
    f = vec4(show_code > 0.5 ? c * (1.0 - a) + e : e, 1.0);
}
"""


class CodeOverlay:
    def __init__(self, eng, source_path, cps=40.0, font_px=None, start_line=28,
                 effect_scale=0.92, effect_center=(0.6, 0.5), enabled=True):
        self.eng, self.enabled = eng, enabled
        self.cps = cps
        self.effect_scale, self.effect_center = effect_scale, effect_center
        W, H = eng.W, eng.H
        k = H / 1080.0
        fs = font_px or round(17 * k)
        self.line_h = round(fs * 1.62)
        self.header_h = round(38 * k)
        mono, cjk = _load_font(MONO_FONTS, fs), _load_font(CJK_FONTS, fs)
        name = os.path.basename(source_path)
        with open(source_path, encoding="utf-8") as fh:
            lines = _highlight(fh.read())

        # ---- 代码长图 (所有行画在一张纹理上) ----
        cw = mono.getlength("0")
        self.gutter_w = round(cw * 5 + 26 * k)
        tw = int(W * 0.9)
        th = min(len(lines) * self.line_h + 4, 32000)
        img = Image.new("RGB", (tw, th), (0, 0, 0))
        d = ImageDraw.Draw(img)
        asc = mono.getmetrics()[0]
        ev_line, ev_x = [], []
        for i, segs in enumerate(lines):
            y = i * self.line_h
            if y + self.line_h > th:
                break
            base = y + (self.line_h - fs) // 2
            num = str(i + 1)
            d.text((self.gutter_w - 18 * k - mono.getlength(num), base), num, font=mono, fill=GUTTER_FG)
            x = float(self.gutter_w)
            first = True
            for text, col in segs:
                for ch in text:
                    font = cjk if _is_cjk(ch) else mono
                    if ch != " ":
                        dy = (asc - font.getmetrics()[0]) if font is cjk else 0
                        d.text((x, base + dy), ch, font=font, fill=col)
                    x += font.getlength(ch)
                    if ch == " " and first:          # 行首缩进直接出现, 不逐个敲
                        continue
                    first = False
                    ev_line.append(i)
                    ev_x.append(x)
            if first:                                # 空行 / 纯缩进行
                ev_line.append(i)
                ev_x.append(x)
        self.ev_line = np.array(ev_line, np.int32)
        self.ev_x = np.array(ev_x, np.float32)
        self.ev0 = int(np.searchsorted(self.ev_line, min(start_line, len(lines) - 1)))
        self.code_tex = eng.ctx.texture((tw, th), 3, img.tobytes())
        self.code_size = (tw, th)

        # ---- 标签栏 ----
        hdr = Image.new("RGB", (W, self.header_h), HEADER_BG)
        hd = ImageDraw.Draw(hdr)
        ui = _load_font(["segoeui.ttf"] + MONO_FONTS, round(14 * k))
        x0, cy = round(14 * k), self.header_h // 2
        s = round(7 * k)
        hd.rounded_rectangle([x0, cy - s, x0 + 2 * s, cy + s], radius=round(3 * k), fill=(53, 116, 240))
        hd.rounded_rectangle([x0 + s, cy, x0 + 2 * s, cy + s], radius=round(2 * k), fill=(245, 196, 66))
        tx = x0 + 2 * s + round(8 * k)
        hd.text((tx, cy), name, font=ui, fill=(223, 225, 229), anchor="lm")
        tab_end = tx + ui.getlength(name) + round(16 * k)
        hd.text((tab_end - round(6 * k), cy), "×", font=ui, fill=(110, 113, 120), anchor="lm")
        hd.rectangle([0, self.header_h - round(2 * k), tab_end + round(8 * k), self.header_h], fill=(53, 116, 240))
        rx = W - round(150 * k)
        hd.polygon([(rx, cy - s), (rx, cy + s), (rx + round(1.6 * s), cy)], fill=(95, 184, 101))
        hd.text((rx + round(22 * k), cy), "Current File", font=ui, fill=(160, 163, 171), anchor="lm")
        hd.line([(0, self.header_h - 1), (W, self.header_h - 1)], fill=(30, 31, 34))
        self.header_tex = eng.ctx.texture((W, self.header_h), 3, hdr.tobytes())

        import glfx
        self.prog = eng.ctx.program(vertex_shader=glfx.FULLSCREEN_VS, fragment_shader=COMPOSITE_FS)
        self.vao = eng.ctx.vertex_array(self.prog, [])
        self.scroll = None
        self.cursor_w = max(2.0, 2 * k)

    def render(self, effect_tex, fbo, t, dt):
        n = len(self.ev_line)
        i = min(self.ev0 + int(max(t, 0.0) * self.cps), n - 1)
        line, x = int(self.ev_line[i]), float(self.ev_x[i])
        view_h = self.eng.H - self.header_h
        target = max(0.0, (line + 1) * self.line_h - 0.82 * view_h)     # 光标行保持在屏幕 82% 高度
        if self.scroll is None:
            self.scroll = target
        self.scroll += (target - self.scroll) * (1 - math.exp(-max(dt, 1e-4) * 9.0))   # 平滑滚动

        fbo.use()
        effect_tex.use(0)
        self.code_tex.use(1)
        self.header_tex.use(2)
        p = self.prog
        p["effect"], p["code"], p["header"] = 0, 1, 2
        p["u_res"] = (self.eng.W, self.eng.H)
        p["code_size"] = self.code_size
        p["header_h"], p["scroll"], p["line_h"] = float(self.header_h), float(self.scroll), float(self.line_h)
        p["cur_line"], p["cur_x"], p["gutter_w"] = float(line), x, float(self.gutter_w)
        p["cursor_w"] = self.cursor_w
        p["blink"] = 1.0 if (t % 1.0) < 0.55 else 0.0
        p["eff_center"], p["eff_scale"] = self.effect_center, self.effect_scale
        p["show_code"] = 1.0 if self.enabled else 0.0
        self.vao.render(moderngl.TRIANGLES, vertices=3)
