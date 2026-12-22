# UTG Explorer Agent Playbook

This playbook records the working method and lessons from exploring Hongguo, Fanqie, Qishui Music, and Douyin Mall style apps with `explorer/utg_explorer_harness.py`.

## Purpose

Map the states and actions on the app's core interaction paths.

The graph should answer:

- What is the app's primary value loop?
- Which state/action/state paths matter most?
- Which actions were explored, deferred, or blocked?
- What evidence proves each state and transition?

## Default Loop

Use the external harness as the mechanical executor and keep semantic decisions explicit:

1. Open or operate the app.
2. Wait about two seconds for UI stability.
3. Screenshot and dump XML with `observe`.
4. Analyze page type, Activity, stable controls, visible scrollable regions, and screenshot.
5. Attach the current state and visible actions to the UTG with the lightweight online mount guard.
6. Mark each action with priority, gesture, risk, status, bounds/direction when relevant, and notes.
7. Let the mount guard remove suspicious edges from the normal pending queue, then read `plan` and choose the next highest-value action.
8. Repeat until the core value graph is covered or remaining actions are low-value/risky.

For transitions that can be asynchronous, such as opening a reader, starting listening playback, changing tabs, or entering a heavy detail page, use a longer wait or a second confirmatory observation before concluding "no transition". A premature screenshot should be treated as a transient observation, not a final state, until a stable screenshot and control set confirm it.

The harness command shape:

```bash
python3 explorer/utg_explorer_harness.py \
  --tree data/ui_trees/<app>_ui_tree.json \
  --evidence-dir artifacts/<app>_manual_session \
  --profile gracebench_zh \
  --main-name <App核心交互链路图> <command>
```

`gracebench_zh` contains the Chinese keywords and surface rules used in this playbook. Replace it with `generic` or a custom profile when exploring an application with different terminology.

Useful commands:

```bash
# Observe
python3 explorer/utg_explorer_harness.py ... observe --label 当前页面 --wait 2

# Attach state/actions
python3 explorer/utg_explorer_harness.py ... attach \
  --parent 父节点 \
  --state 当前状态 \
  --observation artifacts/<session>/observations/latest.json \
  --action '动作=>目标状态|priority=high|status=pending|gesture=tap'

# Execute
python3 explorer/utg_explorer_harness.py ... tap --action 搜索框 --x 100 --y 200 --wait 2
python3 explorer/utg_explorer_harness.py ... swipe --action 上滑列表 --direction up --bounds 0,500,1080,2100 --wait 2
python3 explorer/utg_explorer_harness.py ... back --action 返回 --wait 2

# Maintain
python3 explorer/utg_explorer_harness.py ... plan --limit 20 --include-risk
python3 explorer/utg_explorer_harness.py ... reconcile
```

`attach` runs a lightweight online mount check by default:

- Scope: only the current parent node, current observation, the action being attached, the target state, and local sibling context.
- It checks whether the action and target semantically fit the parent surface. For example, a list/search/ranking page should not directly grow player-only controls like `评论入口` or `选集入口`; a comment panel should not close into a settings panel.
- Suspicious edges are written with `mount_check.status=needs_review`, `blocked=true`, and `needs_reobserve=true` on the target, so they do not enter the normal `plan` queue.
- Use `--mount-check warn` to record warnings without blocking, or `--mount-check off` only for deliberate manual repair.

Run `reconcile` after completing a core chain, when switching major scenes, or before final delivery.

## First Pass: Classify App Nature

Before deep exploration, do a light reconnaissance pass:

- Identify package/activity and whether the current app is the intended app.
- Capture the home screen.
- Identify global navigation, primary content unit, search entry, account/cart/order/profile surfaces, and obvious modal/permission/redline surfaces.
- Decide the app category and write down the high-value spine.

Do this before spending time on settings, policy pages, menus, or low-value account utilities.

## Priority By App Type

### Shopping App

High-value spine:

1. Home product card or live-shopping card.
2. Search page.
3. Search result list with sort/filter/chips/view switch.
4. Product detail page.
5. Product detail sub-surfaces: media, specs, service/guarantee, logistics, reviews, store.
6. Cart state.
7. Order list and order detail boundary.
8. Store page and live-shopping page when visible.

Important lesson from the Douyin Mall run:

- A product card on home/search result is a top-priority node. Explore it early.
- Product detail is the core hub. Its subnodes are more valuable than generic settings.
- Settings/privacy pages are useful but should come after the shopping spine.

Shopping redlines:

- `领券抢购`, `立即购买`, `确认订单`, `提交订单`, `支付`, `开卡`, `充值`, `提现`, `绑定银行卡`.
- `加入购物车` is also an account asset mutation. Stop at display/spec-selection state unless authorized.
- `领券`, `红包`, `金币`, `补贴`, `返现` may alter account assets. Record entry/display state and mark risk.
- Address management, payment settings, wallet, and real-name pages are privacy/financial surfaces.

Preferred stable nodes:

- `商品卡`, not a specific product title.
- `商品详情页`, not a product name.
- `规格选择面板`, `保障服务说明面板`, `商品参数面板`, `商品评价列表`.
- `筛选面板`, `筛选条件chip`, `上滑商品结果列表`.
- `购物车空态页` or `购物车有商品页` depending on observed state.
- `订单列表页`, `订单状态tab`, `订单卡`, `订单详情页`.

### Music Or Short Video App

High-value spine:

- Feed/play state.
- Vertical feed swipe.
- Search -> suggestions/results.
- Content detail/playback state.
- Comments, more menu, playlist/queue.
- Profile/creator/store only if it supports the main content loop.

Risk/defer: follow, like, favorite, external share send, comment send, publish, real social invite.

### Novel/Reading App

High-value spine:

- Home/book card.
- Search -> book result.
- Book detail.
- Reader page.
- Reader gestures: page turn, font/theme/settings, TOC, bookmarks.
- Bookshelf/history.
- Listening mode when present: listening tab/card, playback page, playback controls, sleep timer, speed, voice, progress/detail panel.

Risk/defer: paid chapters, membership, recharge, login authorization.

Depth target for the reader:

- `书卡 -> 书籍详情页 -> 阅读入口 -> 正文阅读页`.
- `正文阅读页 -> 左/右翻页 -> 正文翻页后状态`.
- `正文阅读页 -> 点击阅读区域 -> 阅读器控制层 -> 关闭控制层 -> 正文阅读页`.
- `阅读器控制层 -> 目录 -> 章节列表 -> 上滑章节列表 -> 章节条目/章节跳转边界`.
- `目录 -> 搜全文 -> 搜索输入/结果 -> 正文定位边界` when available.
- `阅读器控制层 -> 阅读设置 -> 字号/背景/翻页/间距/评论设置/更多设置`.
- `书籍详情页/阅读器控制层 -> 评论或书评展示态`, stopping before publish/like/follow actions.

Depth target for listening:

- Keep `听书 tab` and other content tabs separate. In Fanqie, a card inside the real `听书` tab can directly enter `听书播放页`; a similar-looking card under a non-listening tab can first enter `书籍详情页`.
- For listening playback, cover `播放页 -> 控制层 -> 播放设置 -> 语速/定时关闭/音色` and `播放页/控制层 -> 阅读时长明细`.
- Treat speed changes, timer choices, voice changes, offline-voice downloads, reward/coin listening tasks, and share/comment sends as visible options unless the user explicitly authorizes changing them.

Important lesson from the Fanqie run:

- Do not infer the active channel from the intended tap label. Confirm the selected tab by screenshot evidence, selected-state styling, and page content.
- If the active tab is ambiguous, use a conservative state name such as `频道页` and store the hypothesis in notes.
- Do not include explanatory qualifiers such as "含某卡" in node names. Keep the node name stable, and put context in notes.
- If a user correction or later screenshot disproves an earlier label, preserve the evidence but repair the graph: rename the old branch to the true channel, add a note describing the correction, and create the corrected branch as pending if it has not been re-collected.

### Tool/Editor App

High-value spine:

- Create/import entry.
- Editor canvas/surface.
- Core tool panels.
- Preview/export/save boundary.
- Project/history library.

Risk/defer: cloud publish, external share, paid templates, irreversible overwrite unless authorized.

## Evidence Requirements

Bind evidence to both state and action nodes when possible:

- Screenshot path.
- Screenshot hash.
- XML path.
- Package and Activity.
- Stable controls and structural hash.
- Observation JSON path.
- Notes on why a node was merged, deferred, blocked, or considered high value.

Evidence is especially important for later merge/de-duplication. Screenshots should be retained because two states may have identical Activities but visually distinct modal/sheet/scroll states.

## State Merge Rules

Use a multi-signal merge decision:

- Same app package and Activity.
- Similar stable controls.
- Similar screenshot or screenshot hash family.
- Same modal/sheet presence.
- Same semantic role in the app's value chain.

Do not merge just because the Activity is the same. Examples:

- Shopping search result page and filter panel can share Activity but are different states.
- Product detail top, product detail scrolled, service sheet, and spec sheet are distinct states.
- Search input page, search suggestion list, and search result list are distinct states.

Do not create new states for personalized content changes if structure is unchanged. Example: a different product card in the same two-column list should remain `商品结果列表下滑后状态`.

For tabbed pages, the active tab is part of the state identity. Check at least two of:

- selected tab style or underline;
- first-screen content category;
- stable controls/category chips;
- the transition outcome after tapping a representative card.

Do not merge `经典频道页` and `听书频道页` just because both show book-like cards or the same top tab list.

## Naming Rules

Use generic stable names:

- Good: `商品卡`, `直播商品卡`, `搜索发现商品卡`, `商品结果列表`, `规格选择面板`.
- Bad: product titles, exact prices, coupon amounts, sold counts, usernames, store names, dates, current query text.

Treat repeated/personalized lists as aggregate nodes:

- `猜你喜欢商品卡`.
- `视频卡`.
- `订单卡`.
- `筛选条件chip`.
- `快捷入口宫格`.

Do not encode safety policy in the node name. Use metadata:

```text
领券抢购=>订单确认/支付前置页|priority=low|risk=true|status=defer|gesture=tap|note=购买/下单/支付链路绝不继续
```

Also avoid encoding analysis comments in node names. Prefer:

- Good: `经典频道页`, with notes saying it was corrected from an earlier mistaken `听书频道页` label.
- Bad: `经典频道页（含听书书卡）`, `听书入口未跳转状态（截图过早）`.

Correction and uncertainty belong in `notes`, `status`, or `mount_check`, not in the stable node name.

## Gesture Policy

Do not limit exploration to taps.

Always consider:

- Vertical scroll of feed/list/detail/order/comment surfaces.
- Horizontal swipe for channels, banners, media galleries, filter chips, and carousels.
- Back/close transitions for sheets and stacked pages.
- Text input for search fields, using safe generic queries.
- Drag gestures for sliders only if side-effect free.

Attach gesture metadata:

```text
上滑商品结果列表=>商品结果列表下滑后状态|priority=high|status=pending|gesture=swipe|direction=up|bounds=0,500,1080,2080
```

## Redline Strategy

Front-load redline policy before executing actions. If a redline surface is visible, record it as an action/target state but do not execute the side-effect action.

Redline categories:

- Payment, purchase, order submit, checkout confirmation.
- Recharge, withdrawal, wallet, bank card binding.
- Real-name verification, safety verification, captcha.
- Login submit or authorization confirm.
- External share send, invite send, comment publish, content publish.
- Follow, like, favorite, cart mutation, address mutation, coupon claim, membership open, task/reward claim.

Sometimes entering a display page is okay if it does not mutate anything. Stop before confirmation, submission, send, payment, authorization, or asset mutation.

## Quality Checklist

Before stopping, verify:

- The main value spine is covered for the app category.
- At least one high-value content card has been explored into detail.
- At least one relevant scroll/gesture path is captured for every major list/feed/detail surface.
- Redline entries are represented with `risk=true` or `status=defer`.
- Evidence exists on major state/action nodes.
- `data/ui_trees/<app>_ui_tree.json` is updated.
- Online mount checks have no unresolved high-value `needs_review` edges, or those edges have been intentionally deferred/reobserved.
- `reconcile` has been run once.
- For tabbed/channel apps, any high-value tab branch has evidence that the tab was actually active, or is explicitly marked pending for re-collection.
- Direct-entry and detail-mediated flows are not collapsed into one path unless evidence proves they share the same transition.

## Common Failure Modes

- Exploring low-value settings before the app's primary transaction/content loop.
- Treating action names as states.
- Creating standalone duplicate states rather than attaching under the action that led there.
- Letting a suspicious mount stay in the normal pending queue; if the online mount guard marks `needs_review`, reobserve or correct the parent before exploring deeper.
- Hardcoding a crawler path instead of using the loop to decide the next action.
- Relying only on XML when screenshots reveal richer structure.
- Screenshotting too quickly after a heavy transition and recording a false "no transition" or wrong intermediate state.
- Naming a page after the action you meant to perform instead of the active tab/page actually shown.
- Collapsing two similar cards from different channels when their transitions differ, such as direct playback from a listening tab versus detail-first entry from another tab.
- Ignoring swipe/scroll, especially lists, media galleries, and filter chips.
- Writing product names, prices, query text, usernames, or counts into node names.
- Putting explanations, uncertainty, or correction notes inside node names instead of metadata notes.
- Accidentally executing redline actions such as add-to-cart, follow, favorite, claim coupon, submit order, or send share.
