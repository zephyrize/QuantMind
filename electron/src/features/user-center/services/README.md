# services

用途：服务层与数据访问逻辑。

## 说明
- 归属路径：electron\src\features\user-center\services
- 修改本目录代码后请同步更新本 README

## 头像路径

- 本地上传优先使用 `file_url`，缺失时支持从 `uploads/...` 格式的 `file_key` 补全路径。保存时保留 `/uploads/...`，读取时 Web 使用同源路径，Electron 使用当前 API 网关地址。
- 上传完成后校验档案接口返回的本地头像路径，使用档案中的头像更新界面。
- 已有完整路径的 HTTP(S) 地址直接使用。其他对象键通过 `getConfiguredStorageDomain()` 补全域名。

## 策略列表接口兼容（2026-02-20）

- `userCenterService.getUserStrategies` 现兼容后端返回的 `strategies/items/list/array` 多种列表字段。
- `status` 在映射时统一转为小写，避免前端状态筛选与展示因大小写不一致失效。

## 错误信息透传增强（2026-03-03）

- `userCenterService` 的错误处理已支持解析网关统一错误结构：
  - `error.message`
  - `message`
  - `detail`（字符串与 FastAPI 校验数组）
- 用户中心调用失败时，会优先显示后端真实错误原因（如“旧密码错误”“密码需包含至少一个大写字母”），不再只显示泛化状态码错误。
