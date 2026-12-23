# 报告配套代码（无数据）

以下命令从仓库根路径执行。不会自动运行模型或提交结果。

```sh
python3 tools/submission/check_handoff.py
python3 -m unittest discover -s tests -p test_e05_competition_eval.py
python3 -m unittest discover -s tools/submission/delivery -p test_verify_submission_delivery.py
```

## 已验归档的复核

原验证器源码按已部署版本复制，核对 basename 为 results.zip、官方名单、类别/行、CRC 及已知 ZIP SHA。仅持有经授权的独立官方名单和已有归档时使用；不得从待验证 ZIP 反导官方名单。本分支不带真实名单或 ZIP。原名单 SHA256：5d94b34ac95a22bad67077da2385cb897e07b0a9febb766104be4ea3a2123e70。

```sh
python3 tools/submission/delivery/verify_submission_delivery.py verify \
  /path/to/250-Guided-C2-hard-plus2-20261220/results.zip \
  --identity /path/to/authorized-official-stems.json \
  --expected-sha256 910342b2f89c8ca49691948aeb29b31a93bbb30032cde9df18384de6e2247e27
```

## H600 固定 CPU 研究

[固定合同](../../docs/evidence/final250-20261223/CONTRACT.md)与[正式终表](../../docs/evidence/final250-20261223/fixed-cpu/README.md)。保留真实独审通过的 stage.py、donor.py、score.py 与一次性运行 shell 的原字节。运行 shell 仅供理解历史规范，固定原资产工作目录、CPU6 原锁、Fusion 环境、冷验和独立签收；**不要从代码 checkout 启动它**，它不是便携生产命令。预测、权重、测试集及逐样本归因不随代码分发。无需重算即可用 check_handoff.py 审查提交报告引用。

E05 文件的 CLI 同时包含其他历史模型入口；这里仅引用其官方计分函数。R44/R45 源码为真实阶段接口，不等同于已归档完整 #250 生产启动器。
