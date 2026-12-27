# 视觉特效实验 · Python

通过 GPU 绘制流体爱心、星际轨道、星环与花束，对照 Python 脚本、渲染结果和带代码的演示视频。

[手机与电脑浏览](https://johnhuasheng.github.io/project-gallery/python-visuals/) · [作品目录](https://johnhuasheng.github.io/project-gallery/)

## 从这里开始

- [流体爱心](https://github.com/johnhuasheng/python-visuals/blob/main/heart_flow.py)
- [星环](https://github.com/johnhuasheng/python-visuals/blob/main/galaxy_ring.py)
- [花束](https://github.com/johnhuasheng/python-visuals/blob/main/rose_bouquet.py)

[MIT 许可](./LICENSE) · MIT 仅适用于 johnhuasheng 有权许可的原创程序代码。第三方代码、教程与示例、课程文档、数据、模型、硬件设计、字体和影音图片均保留各自权利及原许可。

---

## 原项目文档

# Python 视觉代码 (GPU 版)

| 文件 | 说明 |
|---|---|
| `heart_flow.py` | 心海流光(流体版):湍流水柱组成的 3D 爱心,有沿水流移动的水珠、按重力抛物线飞溅的水滴、底部水花、水面涟漪和波光、被涟漪扭曲的倒影,还有心跳 |
| `galaxy_ring.py` | 星空彼岸:光线追踪的行星和光环(按开普勒速度差速旋转),内圈有螺旋旋涡,云带按纬度以不同速度流动,还有带拖尾的碎屑流和卫星 |
| `star_orbit.py` | 星际轨道:中心一道闪光后,空间站从中间"长"出来并快速展开——桁架一节节伸出,居住环拼合后开始自转,太阳能帆板像手风琴一样打开,每个部件先是全息线框再实体化;下方是光线追踪的地球,每 26 秒循环一次 |
| `rose_bouquet.py` | 花束玫瑰:三束 3D 玫瑰(香槟色配牛皮纸、正红配黑金纸、粉色配珠光白纸),33 朵玫瑰从花苞依次绽放,配叶子、满天星、缎带蝴蝶结、镜面倒影和飘落的花瓣 |
| `codeview.py` | 代码编辑器叠加层:把特效自己的源代码画成 PyCharm 深色编辑器(语法高亮、行号、打字动画、自动滚动),特效叠在代码上 |
| `demo_*_code.mp4` | 带代码的样片,和抖音上那种"代码 + 特效"视频一样 |
| `glfx.py` | 两个特效共用的渲染引擎:HDR 画布、辉光、景深、动态拖影、横向电影光晕、ACES 调色、导出视频 |
| `demo_*.mp4` | 导出的 1080p 60 帧样片 |

## 环境

- 显卡需要支持 OpenGL 3.3(近几年的电脑都支持,这台是 RTX 4070)
- Python 3.9 及以上版本

```bash
pip install numpy moderngl glfw opencv-python
```

导出视频需要 ffmpeg(这台电脑已经装好)。

## 运行

```bash
python heart_flow.py          # 实时窗口
python galaxy_ring.py
python star_orbit.py
python rose_bouquet.py
```

操作:鼠标左键拖动旋转视角,滚轮缩放,空格暂停,R 复位,**C 显示或隐藏代码**,S 截图,Esc/Q 退出

带代码模式需要多装两个库:`pip install pillow pygments`(这台电脑已经装好)。

```bash
python heart_flow.py --save 爱心.mp4 --seconds 15              # 1080p 60 帧
python galaxy_ring.py --save 星空.mp4 --res 3840x2160          # 4K
python heart_flow.py --code --save 爱心_代码.mp4 --seconds 15   # 带代码编辑器 (抖音同款)
python heart_flow.py --code --cps 25 --code-start 60           # 打字慢一点, 从第 60 行开始敲
```

## 原理

1. **粒子运动全在显卡上算**:Python 只在启动时生成一次参数(比如每根光丝的起点、终点、相位),每帧只往显卡传时间。几百万个点的位置由顶点着色器实时计算,所以能稳定 60 帧。
2. **HDR 叠加**:所有光点用"相加"的方式画在 16 位浮点画布上,光丝交汇的地方会自然变得极亮。
3. **辉光 (bloom)**:把画面缩小 7 级再逐级放大叠回去,亮的地方会向外"晕开"。
4. **景深**:离对焦距离越远,光点画得越大越虚,形成圆形的散景光斑。
5. **光线追踪(行星)**:对每个像素算一条视线,先求和球体、圆环平面的交点,再用噪声函数生成云带和笔触纹理,同时计算高光和互相投下的阴影。
6. **ACES 色调映射**:电影工业常用的调色曲线,让高光过渡自然。
7. **流体感(爱心)**:所有水柱共用一个随时间向上流动的 3D 噪声场(湍流),相邻水柱会一起摆动,看起来像一整团水。飞溅的水滴会记住自己脱离水柱的时刻和位置,之后按 `位置 = 起点 + 速度×t + ½×重力×t²` 运动,落到水面后消失。
8. **动态拖影**:每一帧取"当前画面"和"上一帧衰减后的画面"中较亮的那个。静止的东西亮度不变,运动的亮点会留下短暂的拖尾。

想改效果就改文件里的数字:粒子数量(`build_*` 函数)、颜色(着色器里的 `vec3(...)`)、曝光和辉光(`eng.post(exposure=..., bloom=...)`)。
