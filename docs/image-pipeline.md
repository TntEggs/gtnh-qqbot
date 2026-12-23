# QQ 图片识别与人工标注流程

## 目标边界

图片分类不再区分“普通截图 / 服务器截图”，因为普通截图本身也可能展示
GTNH 服务器。实际目标是识别 HV 之后私人维度中的服务器建设截图。

私人维度的地坪特征：

- 黑色混凝土道路宽 1 个区块。
- 道路之间由 3x3 个区块的白色混凝土区域分隔。
- 多个 HV 后期机器和产线集中在这个维度。

其余 Minecraft 截图暂不自动猜测，进入人工标注队列。非 Minecraft 截图在
Minecraft 检测器上线后自动忽略。

## 三阶段流程

1. **截图预筛**：使用分辨率、边框、边缘、颜色复杂度等确定性特征，输出
   `screenshot`、`uncertain` 或 `not_screenshot`。
2. **私人维度检测**：优先使用黑/白混凝土比例、重复网格线和高置信度地坪
   结构；明确命中时直接标记为 `private_dimension`。
3. **CNN 复核**：三分类模型输出 `private_dimension`、`minecraft_other`、
   `not_minecraft`。置信度或 margin 不足时进入人工队列。

## 标签

- `private_dimension`：HV 后私人维度中的 GTNH 建设截图。
- `minecraft_other`：人工确认的服务器截图，但不属于私人维度规则强匹配。
- `not_minecraft`：人工确认的非服务器图片，作为二分类负类自动忽略。

当前人工分类把 `minecraft_other` 和 `private_dimension` 都视为服务器相关；
`not_minecraft` 视为非服务器。

## 使用

指定 QQ 缓存并构建待标注队列：

```powershell
$env:QQ_IMAGE_CACHE_DIR="H:\QQ\Tencent Files\REDACTED_QQ_USER\nt_qq\nt_data\Pic"
python scripts/build_image_review_queue.py
```

查看待标注项：

```powershell
python scripts/review_pending_images.py summary
python scripts/review_pending_images.py stage
python scripts/review_pending_images.py export
```

所有待标注图片会逐张复制到：

```text
data/image_review/unconfirmed/
```

人工确认后，图片会从 `unconfirmed/` 移入：

```text
data/image_review/confirmed/private_dimension/
data/image_review/confirmed/minecraft_other/
data/image_review/confirmed/not_minecraft/
```

文件名格式为 `消息ID__图片哈希.扩展名`，因此仍可反查队列元数据。

人工确认并复制到训练集：

```powershell
python scripts/review_pending_images.py label `
  --message-id MESSAGE_ID `
  --image-hash IMAGE_HASH `
  --label private_dimension
```

三类图片各准备至少数十张人工金标后训练：

```powershell
python scripts/train_image_classifier.py `
  --dataset data/image_review/confirmed `
  --architecture tiny_cnn `
  --epochs 20
```

当前人工金标模型保存在：

```text
models/gtnh_screenshot_classifier.pt
```

模型验证指标见 `models/gtnh_screenshot_classifier.metrics.json`。当前服务器类
只有 63 张，仍属于主动学习基线，不应把低置信度结果自动确认。

## 隐私

- 不把 QQ 原图复制进 Git 仓库。
- `data/` 下只保存本地索引、待标注队列和训练副本，已被 `.gitignore` 排除。
- 队列只保存消息 ID、图片哈希、本地路径和分类置信度，不保存完整聊天正文。

## 群聊自动收图

未来 QQ 消息入口收到图片段时调用：

```python
from src.perception.chat_image_inbox import ChatImageInbox

inbox = ChatImageInbox(
    "data/chat_image_inbox",
    batch_size=500,
    notifier=lambda notice: send_group_message(
        notice.as_dict(),
    ),
)

results = inbox.save_onebot_segments(
    event["message"],
    message_id=event["message_id"],
    group_id=event["group_id"],
    timestamp=event["time"],
)
```

图片会保存到 `data/chat_image_inbox/images/`，SHA-256 自动去重。每新增
30 张，会在 `data/chat_image_inbox/notifications/` 写一份待审核通知，并调用
`notifier` 回调；实际发送 QQ 提醒由消息适配层完成。

## 群聊文字自动存档

文字消息使用同样的分批提醒机制，但独立计数：

```python
from src.perception.chat_message_inbox import ChatConversationInbox

message_inbox = ChatConversationInbox(
    "data/chat_message_inbox",
    batch_size=30,
    classifier_payload=chat_classifier,
    notifier=lambda notice: send_group_message(
        notice.as_dict(),
    ),
)

result = message_inbox.save_onebot_message(
    event["message"],
    message_id=event["message_id"],
    group_id=event["group_id"],
    sender_id=event["sender_id"],
    timestamp=event["time"],
)
```

每条消息保存为独立 JSON，记录文字、发送者标识、时间和可选的文本分类结果。
每累计 500 条生成一次提醒。图片与文字分别使用
`data/chat_image_inbox/` 和 `data/chat_message_inbox/`。
