# Precise Try-On 项目交接文档

> 本文档用于交接给下一个 AI / 工程师，目标是继续在当前 precise-tryon 项目上，把 YOLO 指甲分割公网版扩展到 WiLoR 2D / 双手 / 更完整手部识别版。

---

## 1. 项目概况

### 1.1 当前项目位置

**本地工作目录：**
```
C:\Users\chen\Documents\Codex\2026-05-29\ai-1-index-html-app-js
```

**主要页面：**
- 本地开发页：http://127.0.0.1:4310/precise-tryon.html
- 腾讯云公网页：http://124.220.46.84/precise-tryon.html

### 1.2 服务器信息

**腾讯云服务器：**
- 公网 IP：`124.220.46.84`
- 登录用户：`ubuntu`
- SSH key：`C:\Users\chen\Downloads\nail.pem`
- 临时 key：`C:\Users\chen\Documents\Codex\2026-05-29\ai-1-index-html-app-js\tmp-nail.pem`

**服务器配置（较弱）：**
- 2 核 CPU
- 2GB 内存
- 40GB SSD
- 2Mbps 带宽

**部署目录：**
```
/home/ubuntu/nail-precise-tryon
```

**服务状态：**
- systemd 服务名：`nail-yolo-web`
- 公网可访问：http://124.220.46.84/health

---

## 2. 已完成的工作

### 2.1 前端页面

**文件位置：**
```
precise-tryon.html
precise-tryon.js
precise-tryon.css
```

**核心交互功能：**
- 上传手图
- 加载单手/双手示例
- 请求手部识别接口
- 请求指甲分割接口
- 生成 1024 裁剪框
- 拖动裁剪框
- 确认裁剪后下载 PNG
- 生成指甲彩色大框标注图

### 2.2 已部署的轻量后端

**文件位置：**
```
deploy/yolo-web/app.py
deploy/yolo-web/static/precise-tryon.html
deploy/yolo-web/static/precise-tryon.js
deploy/yolo-web/static/precise-tryon.css
```

**API 能力：**
- `GET /health` - 健康检查
- `POST /api/nail-segment` - YOLO 指甲分割（已工作）
- `POST /api/hand-detect-clean` - 占位接口（stub，不是真 WiLoR）
- 静态托管 `precise-tryon.html`

### 2.3 已修复的问题

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 服务启动失败 | `runtime/` 目录不存在 | 服务器已补目录并成功启动 |
| 公网 502 | 后端服务没起来 | systemd 服务正常运行 |
| 页面提示"没有检测到指甲区域" | 前端在单手场景下把结果过滤空了 | 在 `deploy/yolo-web/static/precise-tryon.js` 里加入 `ensureSingleHandFallback()` |

---

## 3. 当前工作模式

### 3.1 已工作的链路

```
前端网页
  ↓
POST /api/nail-segment
  ↓
YOLO 指甲分割
  ↓
返回 bbox / oriented_box / detections
  ↓
前端绘制彩色大框、裁剪框、下载 PNG
```

### 3.2 还没有接上的链路

`/api/hand-detect-clean` 目前是占位返回：
```json
{
  "num_hands": 0,
  "hands": [],
  "message": "WiLoR is disabled on this lightweight YOLO deployment."
}
```

**问题：**
- 当前公网版没有真正使用 WiLoR
- 双手交叠时的手选择依赖前端 fallback / pseudo hand split

---

## 4. WiLoR 手部检测 API（已实现）

### 4.1 项目位置

```
E:\test_nail_model\nail-detection-api\
```

### 4.2 核心功能

- 手部检测（支持多手）
- 3D 手部姿态估计
- 2D 关键点可视化
- 3D 网格渲染叠加

### 4.3 API 端点

**健康检查：**
```bash
GET /health
```

**手部检测（JSON 结果）：**
```bash
POST /api/detect
Content-Type: multipart/form-data
参数: file (图片文件)

响应格式:
{
  "num_hands": 2,
  "hands": [
    {
      "is_right": true,
      "bbox": [x1, y1, x2, y2],
      "keypoints_3d": [[[x, y, z], ...]],  // 21个关键点
      "keypoints_2d": [[[x, y], ...]],
      "vertices": [[[x, y, z], ...]],      // 778个网格顶点
      "cam_t": [[x, y, z]],
      "focal_length": 9375.0
    }
  ],
  "message": "Success"
}
```

**2D 可视化：**
```bash
POST /api/detect-with-visualization
返回: JPEG 图片（带 2D 关键点标注）
```

**3D 网格渲染：**
```bash
POST /api/detect-with-3d
返回: JPEG 图片（带 3D 网格叠加）
```

### 4.4 关键点说明

21 个关键点索引：

| 索引 | 部位 |
|------|------|
| 0 | 手腕 |
| 1-4 | 大拇指（从近到远）|
| 5-8 | 食指 |
| 9-12 | 中指 |
| 13-16 | 无名指 |
| 17-20 | 小指 |

### 4.5 模型文件

| 文件 | 大小 | 位置 |
|------|------|------|
| `detector.pt` | 52MB | `pretrained_models/` |
| `wilor_final.ckpt` | 2.4GB | `pretrained_models/` |
| `mano_mean_params.npz` | 1.2KB | `pretrained_models/` |
| `MANO_RIGHT.pkl` | 3.7MB | `mano_data/` |

### 4.6 Docker 部署

**构建镜像：**
```bash
docker build -t nail-detection-api .
```

**运行容器（CPU）：**
```bash
docker run -d --name nail-api -p 8088:8000 \
  -v "$(pwd)/pretrained_models:/app/pretrained_models" \
  -v "$(pwd)/mano_data:/app/mano_data" \
  nail-detection-api
```

**运行容器（GPU）：**
```bash
docker run -d --name nail-api --gpus all -p 8088:8000 \
  -v "$(pwd)/pretrained_models:/app/pretrained_models" \
  -v "$(pwd)/mano_data:/app/mano_data" \
  nail-detection-api
```

**检查服务：**
```bash
curl http://localhost:8088/health
```

---

## 5. 下一步工作方向

### 5.1 部署容器版 WiLoR 2D

**目标：** 不仅跑 YOLO，要继续接上 WiLoR 手部检测逻辑。

**优先级：**
1. 旧代码里已经做过双手
2. 旧代码里能判断左右手、每根手指
3. 旧逻辑比当前 fallback 更强
4. **需要去读旧代码，不要自己重新猜**

### 5.2 需要查看的旧代码

**旧项目总路径：**
```
C:\Users\chen\Documents\Codex\2026-05-08\nail-ai-ops-package
```

**重点查看：**
- `user-client` - 旧用户端试戴、手识别、双手选择、3D/WiLoR 相关逻辑

**WiLoR 模型目录：**
```
E:\test_nail_model\WiLoR-main
```

**重点脚本：**
- `scripts/wilor_clean_infer.py` - 在旧环境里确实测通过双手识别

### 5.3 本地容器线索

之前本地 WiLoR 容器运行命令：
```bash
docker run --hostname=aa9b624dea2a \
  --mac-address=b6:0e:95:f6:1c:46 \
  --env=PATH=/usr/local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --env=LANG=C.UTF-8 \
  --env=GPG_KEY=A035C8C19219BA821ECEA86B64E628F8D684696D \
  --env=PYTHON_VERSION=3.10.20 \
  --env=PYTHON_SHA256=de6517421601e39a9a3bc3e1bc4c7b2f239297423ee05e282598c83ec0647505 \
  --env=DEBIAN_FRONTEND=noninteractive \
  --env=PYOPENGL_PLATFORM=osmesa \
  --env=PYTHONUNBUFFERED=1 \
  --volume=E:/test_nail_model/nail-detection-api/mano_data:/app/mano_data \
  --volume=E:/test_nail_model/nail-detection-api/pretrained_models:/app/pretrained_models \
  --network=bridge \
  --workdir=/app \
  -p 8088:8000 \
  --restart=no \
  --runtime=runc \
  -d nail-detection-api
```

**关键信息：**
- 镜像名：`nail-detection-api`
- 容器 API 端口：`8088 -> 8000`
- 需要挂载：`mano_data`、`pretrained_models`

---

## 6. 部署方案选择

### 方案 A：继续在腾讯云上试 WiLoR 轻量 API

**前提：**
- 能把旧 `wilor_clean_infer.py` 抽成一个更轻的 HTTP API
- 尽量不引入过重依赖

**风险：**
- 2GB 内存可能不够
- 推理很可能慢

### 方案 B：腾讯云继续放前端 + YOLO，WiLoR 单独放另一台机器

**架构：**
```
124.220.46.84 (腾讯云)
  - 前端 precise-tryon
  - YOLO nail segment

另一台更强的机器
  - WiLoR / hand-detect-clean
```

**前端同时调：**
- `/api/nail-segment` (腾讯云)
- 外部 wilor-api (另一台机器)

**这是更稳的工程方案。**

---

## 7. 服务器关键命令

### 7.1 SSH 连接

```powershell
ssh -i C:\Users\chen\Documents\Codex\2026-05-29\ai-1-index-html-app-js\tmp-nail.pem ubuntu@124.220.46.84
```

### 7.2 服务管理

```bash
# 查看服务状态
sudo systemctl --no-pager --full status nail-yolo-web

# 查看日志
sudo journalctl -u nail-yolo-web -n 200 --no-pager

# 重启服务
sudo systemctl restart nail-yolo-web
```

### 7.3 健康检查

```bash
# 本机检查
curl http://127.0.0.1/health

# 公网检查
Invoke-WebRequest http://124.220.46.84/health
```

---

## 8. 服务器 systemd 服务配置

**服务文件：**
```
/etc/systemd/system/nail-yolo-web.service
```

**当前配置：**
```ini
[Service]
WorkingDirectory=/home/ubuntu/nail-precise-tryon/yolo-web
Environment=PYTHONUNBUFFERED=1
Environment=NAIL_SEG_MODEL=/home/ubuntu/nail-precise-tryon/yolo-web/models/nails_seg_s_yolov8_v1.pt
ExecStart=/home/ubuntu/nail-precise-tryon/venv/bin/uvicorn app:app --host 0.0.0.0 --port 80
Restart=always
User=root
```

---

## 9. 接手人优先任务清单

### 第一步：不要改公网 YOLO 页面的已工作部分

**保持不变：**
- `/api/nail-segment` 功能
- 当前公网 `precise-tryon.html` 能开的事实
- `ensureSingleHandFallback()` 这类兜底

**保证：**
- 现有公网不回退
- WiLoR 作为增强接入，而不是把现在能跑的链路打坏

### 第二步：阅读旧 WiLoR 接法

**优先阅读：**
1. `C:\Users\chen\Documents\Codex\2026-05-08\nail-ai-ops-package` 里旧用户端试戴代码
2. `E:\test_nail_model\WiLoR-main`
3. `scripts/wilor_clean_infer.py`

**重点找：**
- 旧 `hand-detect-clean` 或等价接口输入输出格式
- 双手 bbox 怎么返回
- 左右手怎么标
- 每根手指怎么标
- 旧前端如何显示双手候选

### 第三步：先本地恢复 WiLoR API，再决定是否上腾讯云

**建议顺序：**
1. 在本地把 WiLoR API 跑通
2. 输出格式尽量对齐当前前端已有结构：
   - `num_hands`
   - `hands`
   - `hand_layers`
   - `visual_occlusion_relations`
   - `imageUrl`
   - `jsonUrl`
3. 本地前端调通
4. 再判断要不要搬到腾讯云，还是拆到更强的机器

### 第四步：如果要继续走容器

**需要整理：**
- Dockerfile
- docker-compose.yml
- README_WILOR_DEPLOY.md

**至少明确：**
- 模型目录挂载点
- `mano_data` 挂载点
- 暴露端口
- API 路由
- 健康检查

---

## 10. 已知坑

1. **腾讯云这台机器资源很紧** - 不适合盲目塞完整 WiLoR
2. **之前 Docker Hub 拉镜像不太稳定** - 如果继续 Docker，可能要配镜像源
3. **旧 WiLoR 与当前轻量版不是同一套输出** - 新接手人要尽量做兼容层，不要硬改前端一大坨
4. **公网页如果改 JS，浏览器缓存可能误导排查** - 出问题时优先强刷

---

## 11. 一句话总结

现在公网版已经是"可访问的 YOLO 指甲分割精确试戴页"，但还不是完整 WiLoR 双手版；下一步应该以旧代码为准，先恢复本地 WiLoR 2D API，再决定是否将其容器化部署到腾讯云或拆到更强服务器。

---

## 附录：已实现代码参考

### A. WiLoR API 核心代码

**文件：** `E:\test_nail_model\nail-detection-api\app\api\hand_detection.py`

**关键函数：**
- `get_model()` - 懒加载 WiLoR 模型
- `get_mano_faces()` - 获取 MANO 网格面片
- `vertices_to_trimesh()` - 顶点转 trimesh 对象
- `detect_hands()` - 手部检测主接口
- `detect_with_visualization()` - 2D 可视化
- `detect_with_3d_rendering()` - 3D 渲染

### B. Dockerfile

**文件：** `E:\test_nail_model\nail-detection-api\Dockerfile`

**关键依赖：**
- Python 3.10-slim
- PyTorch 2.1.0
- pyrender, trimesh
- wilor-mini

### C. 测试命令

```bash
# 测试检测
curl -X POST "http://localhost:8088/api/detect" \
  -F "file=@test.jpg"

# 测试 2D 可视化
curl -X POST "http://localhost:8088/api/detect-with-visualization" \
  -F "file=@test.jpg" -o result_2d.jpg

# 测试 3D 渲染
curl -X POST "http://localhost:8088/api/detect-with-3d" \
  -F "file=@test.jpg" -o result_3d.jpg
```

---

## 联系方式

如有问题，请优先查阅本文档和相关代码注释。如果文档有遗漏或需要更新，请及时补充。
