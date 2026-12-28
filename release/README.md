# release/ — 发布物与证据目录

本目录属于 Apache-2.0 层（见 ../NOTICE.md），随仓库公开，用于发布物完整性与证据追溯。

## 一、文件清单

| 文件 | 说明 |
|------|------|
| `tds_core-0.4.1-py3-none-any.whl` | 引擎内核发布包，纯 Python，零第三方运行时依赖（Python >= 3.9） |
| `tds_core-0.4.1-py3-none-any.whl.sig` | wheel 的 Ed25519 detached 签名（自有密钥，私钥本地保管、不入库） |
| `tds_core_public.pem` | 验签公钥，指纹 `C33CA76AEBA8B861C9CBB419472C213D504E2DF92B761824908AB34C56FFAC0A` |
| `CHECKSUMS.txt` | 本目录全部发布物的 SHA256 |
| `benchmark_auto_vs_native_20261018.md` | AUTO 档 vs ComfyUI 原生 offload 真机对照 |
| `performance_evidence_20261018_090545.md` / `.json` | 仿真台多维压力结果 + 竞品矩阵（仿真项标注 `mode=sim`） |
| `TDS_上架证据报告.md` / `tds_evidence.json` | 上架期证据与结构化数据 |

历史版本 wheel（0.2.0 / 0.3.0）已由 PyPI 承载，不在本目录重复存放。

## 二、校验流程（三步）

```bash
# 1) 逐文件 SHA256 对照
#    与本目录 CHECKSUMS.txt 比对，应逐行一致

# 2) Ed25519 detached 验签（公钥已内置，无需额外参数）
python -m tds.security.verify tds_core-0.4.1-py3-none-any.whl tds_core-0.4.1-py3-none-any.whl.sig

# 3) 公钥指纹核对（首次信任后固化，防公钥整体替换）
#    期望值见本文件第一节与 CHECKSUMS.txt 末尾注释
```

验签通过即表示该 wheel 由本工作室签发且未被篡改。私钥不随包分发，也不存放在任何公开位置。

## 三、数据口径声明

- 真机项与仿真项分开标注；凡 `mode=sim` 均为仿真台结果，不得当作真机实测引用
- 全部性能数据为本项目 2026-10-18 自测口径，非第三方测评，不构成跨环境性能承诺
- 竞品量化数字仅引用公开资料，不混入本项目实测区

## 四、版位与授权

版位额度、能力位与授权条款见：

- [../docs/licensing/EULA-L3.md](../docs/licensing/EULA-L3.md)
- [../docs/licensing/PRICING.md](../docs/licensing/PRICING.md)

## 五、独立实现声明

核心调度逻辑为独立设计实现。对外部引擎仅通过其公开、开放的接口调用：llama.cpp（MIT）公开 API / GGUF 格式，
ComfyUI 官方 custom_node 扩展接口，移动端统一 Adapter 契约。不复制、不内联任何第三方受版权保护的实现代码。

BY LAOMENG 网络工作室（孟祥辉）
