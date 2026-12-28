# NOTICE — TDS 分层许可声明

本仓库**不是单一许可**，按目录分层，任一文件的适用许可以其所在层为准；
有冲突时，文件头 SPDX 标识 > 本文件 > 根 `LICENSE`。
（PyPI 上发布的 `tds-core` wheel 内附同一份声明，位于 dist-info/licenses/。）

## 一、Apache-2.0 层（可自由使用、修改、商用、再分发）

| 路径 | 内容 |
|------|------|
| `tds/sdk.py` | 宿主接入契约：SetupEngine、ZEIP 事件协议 |
| `docs/` | 设计、协议、冻结记录、授权与定价文档 |
| `release/` | 发布物、签名公钥、证据与性能报告 |

全文见 `LICENSE-APACHE-2.0.txt`（Apache License 2.0, January 2004）。
使用时请保留本文件与 `LICENSE-APACHE-2.0.txt`，并在修改过的文件中标注改动。

**边界**：Apache-2.0 只覆盖上表文件。它们调用引擎时仍需有效授权文件，
降低授权门槛不等于授权引擎本身。

## 二、商业许可层（All Rights Reserved，需授权）

| 路径 | 内容 |
|------|------|
| `tds/core/` | 调度核心、语义分类、解码入口、设备协同 |
| `tds/kv/` | KV 分页、预算估算、上下文模式、驱逐策略、标定常量 |
| `tds/registry/` | 模型目录、硬件/软件探测、匹配器 |
| `tds/security/` | 授权校验、发布签名（**仅公钥对外**） |
| `tds/mxh/` | 规范化哈希与校验基元 |
| `tds/adapters/`、`tds/integrations/` | 宿主适配层（随宿主部署，不随包分发） |
| `tds/evolution/` | 演进与晋升档案 |
| `tds/testing/`、`tds/ui/`、`tds/benchmarks/`、`benchmarks/` | 测试台、交互台与基准 |

条款见 `docs/licensing/EULA-L3.md`；定价与权益见 `docs/licensing/PRICING.md`。
未经授权，不得将上述代码用于商业交付、不得再分发、不得绕过授权校验。

## 三、永远不开放

- 签发私钥（`release/.sign/`）
- 客户授权文件（`*.lic`）、客户档案、试用记录、运行时数据

## 四、第三方组件

本仓库不包含、不内联任何第三方受版权保护的源代码；对外部引擎一律通过其公开接口调用：

- llama.cpp（MIT）— 公开 API / GGUF 格式
- ComfyUI — 官方 custom_node 扩展接口
- NCNN / MNN / llama.cpp-mobile — 统一 Adapter 契约

## 五、商标

「太极调度层 TDS」「紫梅」「LAOMENG」「LMSL」为 BY LAOMENG 网络工作室标识，
Apache-2.0 不授予商标使用权（见 Apache-2.0 §6）。白标需 OEM 授权。

---

维护约定：新增目录必须归入上述分层之一并在本文件登记；未登记目录默认为**商业许可层**。
