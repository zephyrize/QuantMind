# user-center

用途：用户中心模块。

## 说明
- 归属路径：electron\src\features\user-center
- 修改本目录代码后请同步更新本 README
- 个人中心相关页面/弹窗的 API 调用统一通过 `SERVICE_ENDPOINTS`（默认走 API Gateway `8000`），避免硬编码端口导致鉴权不一致。

## 手机号绑定/换绑（短信验证码）

本模块在“个人档案”页面提供手机号的绑定/换绑入口：
- 未绑定：发送 `bind_phone` 验证码并绑定手机号
- 已绑定：分别验证旧手机号验证码（`change_phone_old`）与新手机号验证码（`change_phone_new`）后完成换绑

对应后端接口（经 API Gateway 转发）：
- `POST /api/v1/users/me/phone/send-code`
- `POST /api/v1/users/me/phone/bind`
- `POST /api/v1/users/me/phone/change`

## 其他设置

- 模拟盘初始金额：支持以 10 万为步进调整，并受 30 天冷却限制。

## 头像上传和展示

- 个人中心通过 `POST /api/v1/files/upload` 上传图片，再通过 `PUT /api/v1/profiles/me/profile` 保存 `avatar_url`。
- OSS 头像保存为 `/uploads/image/...`。Web 开发环境的 Vite 将 `/uploads/` 和 `/api` 转发到同一个网关。生产环境的反向代理也需要转发这两个路径。
- 排查头像不显示时，检查图片请求的响应类型。即使状态码为 200，返回 `text/html` 也说明拿到的是页面而非图片。
