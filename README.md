# Test Nail Model

AI 美甲模型测试项目，包含 WiLoR 手部重建和指甲检测功能。

## 项目结构

### WiLoR-main
WiLoR 手部 3D 重建模型，用于从 2D 图像重建 3D 手部姿态。

### nail-detection-api
指甲检测 API 服务，提供完整的检测和试穿功能。

### 测试结果
包含多个测试用例的输出结果：
- result_2d_test1.jpg - 2D 检测结果
- result_3d_test1.jpg - 3D 重建结果
- result_fixed_*.jpg - 修复后的结果

## 主要功能

- 手部关键点检测
- 3D 手部姿态重建
- 指甲区域分割
- 美甲试穿预览

## 模型文件

**注意**：由于模型文件过大（超过 100MB），未包含在本仓库中。请从以下位置下载：

- `pretrained_models/detector.pt` - 手部检测模型
- `pretrained_models/wilor_final.ckpt` - WiLoR 重建模型

## 环境要求

- Python 3.8+
- PyTorch
- OpenCV
- 其他依赖见 `requirements.txt`

## 使用说明

```bash
# 安装依赖
pip install -r requirements.txt

# 运行测试
python test_mini.py
```

## 文档

详细的移交文档请查看：
- `HANDOVER-PRECISE-TRYON.md` - 精准试穿功能说明

## 许可证

请查看各子项目的 LICENSE 文件。

---
创建时间：2026-06-06
