# 胶片冲洗暗房换槽巡检

小型传统机器学习后端。Isolation Forest 与阈值敏感性。提供台账校验与导入、参数校验与同步计算、结果复核和 CSV 导出。完整业务口径见 [BUSINESS.md](BUSINESS.md)。

## 本地运行

```sh
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19348/api/health
curl -fsS http://127.0.0.1:19348/api/spec
```

API 默认监听 `127.0.0.1:19348`。接口文档在 `/api/docs`，机器可读规范在 `/api/openapi.json`。数据保存在 SQLite 具名卷中，`docker compose down` 后仍可使用。服务首次启动会装载模拟业务数据。

| 本地演示账号 | 口令 | 权限 |
|---|---|---|
| `analyst@demo.local` | `Demo-2611!` | 导入数据、运行计算、核对结果 |
| `admin@demo.local` | `Demo-2611!` | 分析员权限及结果复核 |
| `viewer@demo.local` | `Demo-2611!` | 查阅来源、已批准的结果并导出 CSV |

## API 工作流

1. `POST /api/auth/login` 接收带 `email`、`password` 的 JSON。后续业务请求通过 `Authorization: Bearer <access_token>` 鉴权。
2. `GET /api/spec` 查看 CSV 列、参数和结果口径。`GET /api/datasets` 查找演示台账，或用 `POST /api/datasets` 提交带 `name`、`csv` 的 JSON。
3. `POST /api/runs` 提交 `dataset_id`、`label` 和可选的 `settings`。响应包含运行 ID 及最终状态。`GET /api/runs/{id}` 返回业务指标、表格或失败原因。
4. 负责人调用 `POST /api/runs/{id}/review`，提交 `decision`（`approved` 或 `rejected`）和 `note`。批准后可通过 `GET /api/runs/{id}/export/{table_key}` 下载业务表。表名和字段从运行结果取得。

### 分段评分与交班送签

交班来不及等整班 256 棵树算完时，走分段运行，森林与校准线一次冻结、每段最多补算 32 棵树，未算树用结构路径极值给出严格分数上下界：

1. `POST /api/incremental-runs` 用与普通运行相同的 `dataset_id`、`label`、`settings` 创建分段运行，返回 `scoring` 状态的运行 ID。
2. `POST /api/incremental-runs/{id}/advance`，请求体 `{"max_segments": 1}`（1–8），逐段推进并落库进度。响应的 `snapshot` 给出每条控制条的 `score_low/score_high`、`triage_certain`，以及每个批次的 `state`：`pending`（待算）、`ready_to_sign`（待签核，主单/档位/顺序已锁定）、`signed`（已签核）。
3. 负责人对 `ready_to_sign` 批次调用 `POST /api/incremental-runs/{id}/sign-batch`，提交 `change_id` 和 `note`。签核只追加、重复送签返回 409，已签负载冻结签核时刻的分数范围（`score_range_signed`）与结论。
4. `GET /api/incremental-runs/{id}` 查看分段进度、逐段历史、已签与待算批次；`GET /api/incremental-runs/{id}/export/handoff` 下载交接 CSV，`handoff_state` 列区分 `已签核/待签核/待算`。
5. 中断后重新 `advance` 即按原森林指纹和已落库分段续跑，不会重复送签；全算后结果与同步运行的换槽回查单一致。

## 代码与配置

- `backend/src/domain` 实现数据规范、模拟样本和业务算法。
- `backend/src/services` 与 `backend/src/models` 实现台账、计算、用户权限和复核记录。
- `backend/src/routes`、`schemas` 和 `controllers` 提供 FastAPI 接口与输入输出约束。
- `backend/migrations` 和 `backend/scripts` 提供 SQLite 初始化和可重复执行的演示数据装载。

可在 `.env` 中配置 `BACKEND_PORT`、`SEED_DEMO` 和 `JWT_SECRET`。演示账号、默认签名密钥及模拟台账用于本地验证。启用演示数据也可执行 `docker compose exec -T backend python -m scripts.seed_demo`。
