# Nail Detection API

基于 WiLoR 的手部检测与 3D 姿态估计 API 服务。

## 功能

- 手部检测（支持多手）
- 3D 手部姿态估计
- 2D 关键点可视化
- 3D 网格渲染叠加

## 快速开始

### 1. 构建 Docker 镜像

```bash
docker build -t nail-detection-api .
```

### 2. 运行容器

```bash
# 使用 GPU（推荐）
docker run -d --name nail-api --gpus all -p 8088:8000 \
  -v "$(pwd)/pretrained_models:/app/pretrained_models" \
  -v "$(pwd)/mano_data:/app/mano_data" \
  nail-detection-api

# 仅使用 CPU
docker run -d --name nail-api -p 8088:8000 \
  -v "$(pwd)/pretrained_models:/app/pretrained_models" \
  -v "$(pwd)/mano_data:/app/mano_data" \
  nail-detection-api
```

### 3. 检查服务

```bash
curl http://localhost:8088/health
# {"status": "healthy"}
```

## API 端点

### GET /health

健康检查。

### POST /api/detect

手部检测，返回 JSON 结果。

**请求：** `multipart/form-data`
- `file`: 图片文件

**响应：**
```json
{
  "num_hands": 2,
  "hands": [
    {
      "is_right": true,
      "bbox": [267.0, 159.0, 410.0, 281.0],
      "keypoints_3d": [[[x, y, z], ...]],
      "keypoints_2d": [[[x, y], ...]],
      "vertices": [[[x, y, z], ...]],
      "cam_t": [[x, y, z]],
      "focal_length": 9375.0
    }
  ],
  "message": "Success"
}
```

### POST /api/detect-with-visualization

返回带 2D 关键点标注的图片。

**请求：** `multipart/form-data`
- `file`: 图片文件

**响应：** JPEG 图片

### POST /api/detect-with-3d

返回带 3D 网格渲染叠加的图片。

**请求：** `multipart/form-data`
- `file`: 图片文件

**响应：** JPEG 图片

### POST /api/detect-base64

使用 Base64 编码图片检测。

**请求：** `application/x-www-form-urlencoded`
- `image_base64`: Base64 编码的图片

**响应：** 同 `/api/detect`

## 使用示例

### cURL

```bash
# 检测
curl -X POST "http://localhost:8088/api/detect" \
  -F "file=@test.jpg"

# 2D 可视化
curl -X POST "http://localhost:8088/api/detect-with-visualization" \
  -F "file=@test.jpg" -o result_2d.jpg

# 3D 渲染
curl -X POST "http://localhost:8088/api/detect-with-3d" \
  -F "file=@test.jpg" -o result_3d.jpg
```

### Python

```python
import requests

# 检测
with open("test.jpg", "rb") as f:
    resp = requests.post("http://localhost:8088/api/detect", files={"file": f})
    print(resp.json())

# 3D 渲染
with open("test.jpg", "rb") as f:
    resp = requests.post("http://localhost:8088/api/detect-with-3d", files={"file": f})
    with open("result_3d.jpg", "wb") as out:
        out.write(resp.content)
```

## 模型文件

| 文件 | 大小 | 位置 |
|------|------|------|
| `detector.pt` | 52MB | `pretrained_models/` |
| `wilor_final.ckpt` | 2.4GB | `pretrained_models/` |
| `mano_mean_params.npz` | 1.2KB | `pretrained_models/` |
| `MANO_RIGHT.pkl` | 3.7MB | `mano_data/` |

首次运行时自动从 HuggingFace 下载缺失文件。

## 关键点说明

21 个关键点：

| 索引 | 部位 |
|------|------|
| 0 | 手腕 |
| 1-4 | 大拇指 |
| 5-8 | 食指 |
| 9-12 | 中指 |
| 13-16 | 无名指 |
| 17-20 | 小指 |

## 目录结构

```
nail-detection-api/
├── app/
│   ├── main.py
│   └── api/hand_detection.py
├── pretrained_models/
│   ├── detector.pt
│   ├── wilor_final.ckpt
│   └── mano_mean_params.npz
├── mano_data/
│   └── MANO_RIGHT.pkl
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 故障排除

**Windows 无法运行**：pyrender 不支持 Windows 离屏渲染，请使用 Docker。

**模型加载慢**：首次加载约 2.4GB 模型，需等待 1-2 分钟。

**内存不足**：建议至少 8GB 可用内存。
