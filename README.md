# TDS 太极调度层

> 宿主无关的「权重—显存」动态调度中间层。把显存当分层缓存经营：热的权重留在显存，冷的沉到内存或本地 SSD，下一步要用的提前取回。

[![PyPI](https://img.shields.io/pypi/v/tds-core)](https://pypi.org/project/tds-core/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-layered%20%2F%20commercial-orange)](NOTICE.md)
[![Release](https://img.shields.io/badge/release-v0.4.1-blue)](https://github.com/mxh678988/LMSL-TDS/releases)

[![太易 · 紫梅桌面 界面：紫梅卦象盘与显存水位账本](https://mxh678988.github.io/LMSL-TDS/assets/zimei-share-1200x630.png)](https://mxh678988.github.io/LMSL-TDS/)

当前发布：`tds-core 0.4.1`，PyPI 与 GitHub 双渠道同步。

- **官网与演示**：<https://mxh678988.github.io/LMSL-TDS/>
- **60 秒完整演示**：[zimei-demo-60s-v1.0.mp4](https://mxh678988.github.io/LMSL-TDS/assets/zimei-demo-60s-v1.0.mp4)（1280×800，逐帧采自真实运行界面）
- **ComfyUI 一键安装**：[Comfy Registry · lmsl-tds-nodes](https://registry.comfy.org/nodes/lmsl-tds-nodes)（Manager 里搜 `TDS`，装 `0.1.0`，依赖 `tds-core>=0.4.1`）

## 它解决什么问题

显存不够时，主流框架的选择往往是「装不下就 OOM」。但显存只是存储层级里最贵的一层，下面还有内存和本地 SSD，
装不下本不该等于失败。TDS 把这件事当缓存问题处理：按冷热决定谁留在显存，谁沉下去，下一步要用的提前取回来。

输入 → 语义分类（八域）→ 调度决策（冷热 / 预取 / 淘汰 / 压力保护）→ 适配器接入 → 显存 · 内存 · SSD

## 安装

```bash
pip install tds-core
```

引擎内核为纯 Python，无第三方运行时依赖（生产环境不需要 torch / comfy）。

## ComfyUI 节点

想在界面上先看到 TDS 在管什么，装桥接包 `LMSL-TDS-ComfyNode` 即可：一个只读探针节点，把显存占用与版位直接输出到工作流，装完拖一个节点就能看。桥接层为 Apache-2.0，只 import 内核、不复制实现，可单独取用。

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/mxh678988/LMSL-TDS-ComfyNode
# 或在 ComfyUI-Manager 里用 Install via Git URL 填同一地址
```

## 最小用法

```python
from tds.api import TDSRuntime

rt = TDSRuntime(config=cfg)
rt.register_adapter(MyAdapter(...), "my-host")
rt.attach("my-host")
decision = rt.run_task(...)   # {step, primary, scores, pressure, action, plan, applied}
```

适配层只需实现 5 个契约方法：`load` / `unload` / `prefetch` / `vram_state` / `io_cost`。
接 ComfyUI、llama.cpp 或自研后端是同等成本。

> `tds.adapters` 是随宿主部署的可选配件，不随 `tds-core` 分发；接入方按 `BaseAdapter` 契约自行实现即可。

## 三层结构

```
[语义感知层]  八域分类 → 任务画像
[调度决策层]  冷热权衡 / 预取 / 淘汰 / 压力保护 / 显存预算
[执行接入层]  统一 Adapter 契约 → ComfyUI / llama.cpp / 自研
              ↓
存储层级：GPU 显存 → CPU 内存 → 本地 SSD
```

## 关键特性

- **宿主无关**：同一套调度逻辑跑在 ComfyUI、llama.cpp、自研链上
- **零第三方运行时依赖**：内核 `pip install` 后可直接导入
- **八域语义分类**驱动任务画像，据此决定驻留优先级
- **冷热分层 + 启发式预取 + 淘汰序**，配合显存预算与压力保护
- **KV 分页与块级管理**，含量化档位与联合标定
- **发布包完整性**：Ed25519 detached 签名 + SHA256 清单，公钥指纹可固化
- **分层许可**：社区版无授权文件即可运行

## 许可与版位

本仓库**不是单一许可**，按目录分层，完整清单见 [NOTICE.md](NOTICE.md)：

- **Apache-2.0 层**：`tds/sdk.py`（宿主接入契约）、`docs/`
- **商业许可层**（保留所有权利，需授权）：引擎本体 `tds/core/`、`tds/kv/`、`tds/registry/`、`tds/security/`、`tds/mxh/`，以及 `tds/adapters/`、`tds/integrations/`、`tds/evolution/` 等
- 签发私钥与客户授权文件永不外发

版位额度（代码内定义，非宣传口径）：

| 版位 | 模型规模上限 | 上下文 | 并发 | 附加能力位 |
|------|------|------|------|------|
| 社区版（无授权文件） | 12B | 8192 | 1 | — |
| 专业版 Pro | 1000B | 131072 | 2 | cuda_graph、kv_paging、studio、quant |
| 工作室版 Studio | 1000B | 262144 | 4 | + multi_machine |
| OEM 白标 | 1000B | 262144 | 32 | + white_label |

授权条款见 [docs/licensing/EULA-L3.md](docs/licensing/EULA-L3.md)，定价见 [docs/licensing/PRICING.md](docs/licensing/PRICING.md)。

## 已知边界

- 多卡调度未实现，主场景为单机单卡
- 移动端适配器为预留形态，尚未实现
- `release/` 下性能数据为 2026-10-18 本机自测口径，仿真项标注 `mode=sim`，非第三方测评

## 文档

- 官网 / 对比页 / 集成文档：`docs/website/`
- 阶段设计与基线：`docs/phase0_baseline.md`、`docs/phase2b_design.md`、`docs/phase3_*.md`
- 发布证据与性能报告：`release/`
- 路线：`docs/roadmap.md`

## 版本与完整性校验

| 项 | 值 |
|---|---|
| 当前版本 | `tds-core 0.4.1` |
| wheel | `tds_core-0.4.1-py3-none-any.whl`（571006 B） |
| SHA256 | `FC2729D71978425CCEB08E2EC168C50964A015A0634F95C147330F03FB0EB244` |
| 签名公钥 | `release/tds_core_public.pem`，指纹 `C33CA76AEBA8B861C9CBB419472C213D504E2DF92B761824908AB34C56FFAC0A` |

```bash
# 逐文件摘要
release/CHECKSUMS.txt

# 验签
python -m tds.security.verify tds_core-0.4.1-py3-none-any.whl tds_core-0.4.1-py3-none-any.whl.sig
```

## 独立实现声明

核心调度逻辑为独立设计实现，拥有完整自主知识产权。对外部推理引擎的调用均通过其公开、开放的接口完成：
llama.cpp（MIT License）仅通过公开 API / GGUF 格式交互，ComfyUI 仅通过官方 custom_node 扩展接口交互，
移动端后端（NCNN / MNN / llama.cpp-mobile）仅通过统一 Adapter 契约对接。不复制、不内联任何第三方受版权保护的实现代码。

BY LAOMENG 网络工作室（孟祥辉）· 独立实现
