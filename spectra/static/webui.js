/**
 * Spectra-bot Schema-Driven Config Studio (zero-build ES module).
 *
 * Dynamically renders all configuration sections from AppConfig.model_json_schema()
 * so future sections appear automatically without frontend changes.
 */

const TOKEN_STORAGE_KEY = "spectra_webui_token";
const THEME_STORAGE_KEY = "spectra_webui_theme";
export const CHAT_ACTIVE_SESSION_STORAGE_KEY = "spectra_webui_chat_active_session";

export const VALID_WEBUI_PAGES = Object.freeze([
  "overview",
  "chats",
  "eval-replay",
  "personas",
  "model-presets",
  "stickers",
  "diaries",
  "memories",
  "character-kb",
  "kb",
  "logs",
  "usage",
  "model-calls",
  "settings",
]);
const VALID_WEBUI_PAGE_SET = new Set(VALID_WEBUI_PAGES);

function normalizeHashPageToken(hash) {
  const raw = String(hash ?? "").trim();
  if (!raw) return "";
  return raw
    .replace(/^#/, "")
    .trim()
    .replace(/^\/+/, "")
    .replace(/\/+$/, "")
    .trim()
    .toLowerCase();
}

export function parsePageFromHash(hash) {
  const token = normalizeHashPageToken(hash);
  if (token && VALID_WEBUI_PAGE_SET.has(token)) {
    return token;
  }
  return "overview";
}

export function isExplicitInvalidPageHash(hash) {
  const raw = String(hash ?? "").trim();
  if (!raw || raw === "#" || raw === "#/") {
    return false;
  }
  const token = normalizeHashPageToken(raw);
  return !VALID_WEBUI_PAGE_SET.has(token);
}

export function syncPageHash(page, { replace = false } = {}) {
  if (typeof window === "undefined" || !window.location) return false;
  const safePage = VALID_WEBUI_PAGE_SET.has(page) ? page : "overview";
  const targetHash = `#${safePage}`;
  if (window.location.hash === targetHash) {
    return false;
  }
  try {
    if (window.history) {
      if (replace && typeof window.history.replaceState === "function") {
        window.history.replaceState(null, "", targetHash);
        return true;
      }
      if (!replace && typeof window.history.pushState === "function") {
        window.history.pushState(null, "", targetHash);
        return true;
      }
    }
    if (replace && typeof window.location.replace === "function") {
      window.location.replace(targetHash);
      return true;
    }
    window.location.hash = targetHash;
    return true;
  } catch {
    return false;
  }
}

export function getStoredChatSessionKey() {
  try {
    if (typeof sessionStorage === "undefined") return "";
    return String(
      sessionStorage.getItem(CHAT_ACTIVE_SESSION_STORAGE_KEY) || ""
    ).trim();
  } catch {
    return "";
  }
}

export function setStoredChatSessionKey(sessionKey) {
  try {
    if (typeof sessionStorage === "undefined") return;
    const next = String(sessionKey || "").trim();
    if (next) {
      sessionStorage.setItem(CHAT_ACTIVE_SESSION_STORAGE_KEY, next);
    } else {
      sessionStorage.removeItem(CHAT_ACTIVE_SESSION_STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors (private mode / disabled sessionStorage)
  }
}

const SECRET_SCALAR_RE =
  /^(api_key|auth_token|access_token|secret|password)$|(_key|_token|_secret|_password)$/i;
const SECRET_LIST_RE = /(_keys|_tokens|_secrets|_passwords)$/i;
const SECRET_HEADER_KEY_RE = /(authorization|api[-_]?key|token|secret)/i;
const CJK_RE = /[\u4e00-\u9fff]/;

const ENUM_LABELS = {
  blacklist: "黑名单 (blacklist)",
  whitelist: "白名单 (whitelist)",
  on: "开启 (on)",
  off: "关闭 (off)",
  shadow: "影子模式 (shadow)",
  auto: "自动识别 (auto)",
  always: "始终发送 (always)",
  never: "永不发送 (never)",
  system_one: "System One 决策协议 (system_one)",
  openai_decision: "OpenAI 决策协议 (openai_decision)",
  openai_chat: "通用 OpenAI 兼容 LLM（如 DeepSeek）(openai_chat)",
  openai: "OpenAI 兼容 (/v1/chat/completions)",
  anthropic: "Anthropic 原生 (/v1/messages)",
  anthropic_messages: "Anthropic Messages (/v1/messages)",
  "5m": "5 分钟 (5m)",
  "1h": "1 小时 (1h)",
  random: "随机区间 (random)",
  log: "对数延迟 (log)",
  regex: "正则表达式 (regex)",
  words: "分隔符列表 (words)",
  possibility_reply: "随机概率回复 (possibility_reply)",
  "": "默认 / 留空 (default)",
  none: "关闭 (none)",
  minimal: "极低 (minimal)",
  low: "低 (low)",
  medium: "中 (medium)",
  high: "高 (high)",
  max: "最高 (max)",
  tavily: "Tavily 搜索 (tavily)",
  bocha: "博查搜索 (bocha)",
  brave: "Brave 搜索 (brave)",
  firecrawl: "Firecrawl 搜索与抓取 (firecrawl)",
  baidu_ai_search: "百度 AI 搜索 (baidu_ai_search)",
  exa: "Exa 语义搜索 (exa)",
  anysearch: "AnySearch 搜索 (anysearch)",
  deepseek: "DeepSeek 搜索 (deepseek)",
  serpapi: "SerpApi (Google) 搜索 (serpapi)",
  DEBUG: "调试 (DEBUG)",
  INFO: "信息 (INFO)",
  WARNING: "警告 (WARNING)",
  ERROR: "错误 (ERROR)",
  CRITICAL: "严重 (CRITICAL)",
  sanitized: "中性脱敏描述 (sanitized)",
  placeholder: "极简占位标签 (placeholder)",
  raw: "保留原始描述 (raw)",
};

/* ---------- Pure Exported Schema & Widget Helpers ---------- */

export function formatEnumLabel(value) {
  const key = String(value);
  return Object.prototype.hasOwnProperty.call(ENUM_LABELS, key)
    ? ENUM_LABELS[key]
    : key;
}

export function splitStickerTags(raw) {
  return Array.from(
    new Set(
      String(raw || "")
        .split(/[,，、;\n]+/)
        .map((s) => s.trim())
        .filter(Boolean)
    )
  );
}

export const STICKER_PREVIEW_VERSION = 2;

export function buildStickerImageUrl(
  stickerId,
  { preview = false, imageV = "" } = {}
) {
  const base = `/api/stickers/${encodeURIComponent(String(stickerId))}/image`;
  const params = new URLSearchParams();
  if (preview) params.set("preview", "1");
  const ver = String(imageV || "").trim();
  if (ver) params.set("v", ver);
  const qs = params.toString();
  return qs ? `${base}?${qs}` : base;
}

export function buildStickerImageCacheKey(
  stickerId,
  { preview = true, imageV = "" } = {}
) {
  return `${stickerId}:${preview ? `p${STICKER_PREVIEW_VERSION}` : "o"}:${imageV || ""}`;
}

export const STICKER_SOURCE_LABELS = {
  manual: "手工",
  meme_pack: "图包",
  qq_favorite: "QQ收藏",
  auto_tool: "AI心动",
  auto_popular: "群友高频",
};

export function formatStickerSourceLabel(source) {
  const key = String(source || "manual").trim().toLowerCase();
  return STICKER_SOURCE_LABELS[key] || key || "手工";
}

export function formatStickerDailyQuotaLabel(used, limit) {
  const safeUsed = Math.max(
    0,
    Number.isFinite(Number(used)) ? Math.trunc(Number(used)) : 0
  );
  const safeLimit = Math.max(
    0,
    Number.isFinite(Number(limit)) ? Math.trunc(Number(limit)) : 0
  );
  if (safeLimit <= 0) {
    return `今日自动收图 ${safeUsed}（不限）`;
  }
  return `今日自动收图 ${safeUsed}/${safeLimit}`;
}

export function matchesStickerFilter(
  item,
  { category = "", source = "", q = "", includeDisabled = true } = {}
) {
  if (!item || typeof item !== "object") return false;
  if (!includeDisabled && !item.enabled) return false;
  const cat = String(category || "").trim();
  if (cat && String(item.category || "").trim() !== cat) return false;
  const src = String(source || "").trim();
  if (src && src.toLowerCase() !== "all" && String(item.source || "manual").trim() !== src) {
    return false;
  }
  const qCf = String(q || "").trim().toLowerCase();
  if (qCf) {
    const hayParts = [
      item.description || "",
      Array.isArray(item.emotion_tags) ? item.emotion_tags.join(" ") : "",
      Array.isArray(item.usage_scenarios) ? item.usage_scenarios.join(" ") : "",
      item.ocr_text || "",
      item.category || "",
      item.pack_id || "",
    ];
    const hay = hayParts.join(" ").toLowerCase();
    if (!hay.includes(qCf)) return false;
  }
  return true;
}

export function areStickerListsEqual(prevList, nextList) {
  if (!Array.isArray(prevList) || !Array.isArray(nextList)) return false;
  if (prevList.length !== nextList.length) return false;
  for (let i = 0; i < prevList.length; i += 1) {
    const a = prevList[i];
    const b = nextList[i];
    if (!a || !b) return false;
    if (
      a.id !== b.id ||
      Boolean(a.enabled) !== Boolean(b.enabled) ||
      Boolean(a.pinned) !== Boolean(b.pinned) ||
      (a.source || "") !== (b.source || "") ||
      (a.updated_at || 0) !== (b.updated_at || 0) ||
      (a.use_count || 0) !== (b.use_count || 0) ||
      (a.group_seen_count || 0) !== (b.group_seen_count || 0) ||
      (a.group_speaker_count || 0) !== (b.group_speaker_count || 0) ||
      Boolean(a.has_embedding) !== Boolean(b.has_embedding) ||
      (a.image_v || "") !== (b.image_v || "") ||
      (a.category || "") !== (b.category || "") ||
      (a.description || "") !== (b.description || "") ||
      (a.ocr_text || "") !== (b.ocr_text || "")
    ) {
      return false;
    }
  }
  return true;
}

export function applyLocalizedStickerRollback(currentList, item, origIndex) {
  const list = Array.isArray(currentList) ? currentList.slice() : [];
  if (!item || typeof item.id === "undefined") return list;
  const existingIdx = list.findIndex((s) => s.id === item.id);
  if (existingIdx >= 0) {
    list[existingIdx] = item;
    return list;
  }
  const insertAt = Math.max(
    0,
    Math.min(list.length, Number.isInteger(origIndex) ? origIndex : list.length)
  );
  list.splice(insertAt, 0, item);
  return list;
}

export function applyLocalizedBatchRollback(currentList, entries, deletedIdsSet) {
  let list = Array.isArray(currentList) ? currentList.slice() : [];
  const deleted = deletedIdsSet instanceof Set ? deletedIdsSet : new Set();
  const ordered = Array.isArray(entries)
    ? entries.slice().sort((a, b) => (a.origIndex ?? 0) - (b.origIndex ?? 0))
    : [];
  for (const entry of ordered) {
    if (!entry || !entry.sticker || deleted.has(entry.sticker.id)) continue;
    list = applyLocalizedStickerRollback(list, entry.sticker, entry.origIndex);
  }
  return list;
}

export function deriveStickerCategories(stickers) {
  if (!Array.isArray(stickers)) return [];
  return Array.from(
    new Set(
      stickers
        .map((s) => String(s?.category || "").trim())
        .filter(Boolean)
    )
  ).sort();
}

export function formatStickerGroupHeatLabel(seenCount, speakerCount) {
  const seen = Math.max(0, Math.trunc(Number(seenCount) || 0));
  if (seen <= 0) return "";
  const speakers = Math.max(0, Math.trunc(Number(speakerCount) || 0));
  return speakers > 0
    ? `近30天群聊 ${seen} 次（${speakers}人）`
    : `近30天群聊 ${seen} 次`;
}

export function formatStickerHotSpeakerLabel(speakerCount, capped = false) {
  const speakers = Math.max(0, Math.trunc(Number(speakerCount) || 0));
  if (capped || speakers >= 64) {
    return `${Math.max(64, speakers)}+ 人发过`;
  }
  return `${speakers} 人发过`;
}

export function formatStickerHotRejectReason(
  reason,
  expiresAt = 0,
  nowSec = Math.floor(Date.now() / 1000)
) {
  const key = String(reason || "").trim().toLowerCase();
  const labelMap = {
    user_deleted: "手动删图",
    manual_blacklist: "手动拉黑",
    jev_rejected: "Jev 筛除",
    vlm_rejected: "VLM 拒绝",
  };
  const base = labelMap[key] || (key ? key : "已拉黑");
  const exp = Math.trunc(Number(expiresAt) || 0);
  if (exp <= 0) {
    return `${base} · 永久`;
  }
  const remainDays = Math.max(1, Math.ceil((exp - nowSec) / 86400));
  return `${base} · 剩余约 ${remainDays} 天`;
}

export function formatStickerHotRelativeTime(
  epochSec,
  nowSec = Math.floor(Date.now() / 1000)
) {
  const ts = Math.trunc(Number(epochSec) || 0);
  if (ts <= 0) return "未知";
  const diff = Math.max(0, Math.trunc(Number(nowSec) || 0) - ts);
  if (diff < 60) return "刚刚";
  if (diff < 3600) return `${Math.floor(diff / 60)} 分钟前`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} 小时前`;
  const days = Math.floor(diff / 86400);
  return `${days} 天前`;
}

export const STICKER_AI_TEXT_BATCH_SIZE = 16;
export const STICKER_AI_VISION_BATCH_SIZE = 4;
export const STICKER_AI_APPLY_BATCH_SIZE = 50;
export const STICKER_AI_PREVIEW_CONCURRENCY = 2;

export const STICKER_AI_FIELD_LIMITS = {
  description: 80,
  emotion_tags_count: 6,
  emotion_tag_len: 16,
  usage_scenarios_count: 5,
  usage_scenario_len: 24,
  ocr_text: 120,
  category: 24,
};

const STICKER_AI_FIELD_LABELS = {
  description: "描述",
  emotion_tags: "情绪标签",
  usage_scenarios: "适用场景",
  ocr_text: "图内配字",
  category: "分类",
};

export function chunkStickerAiIds(ids, vision = false) {
  const chunkSize = vision
    ? STICKER_AI_VISION_BATCH_SIZE
    : STICKER_AI_TEXT_BATCH_SIZE;
  const deduped = [];
  const seen = new Set();
  if (Array.isArray(ids)) {
    for (const raw of ids) {
      const id = Number(raw);
      if (!Number.isSafeInteger(id) || id <= 0 || seen.has(id)) continue;
      seen.add(id);
      deduped.push(id);
    }
  }
  const chunks = [];
  for (let i = 0; i < deduped.length; i += chunkSize) {
    chunks.push(deduped.slice(i, i + chunkSize));
  }
  return chunks;
}

export function selectAllFilteredStickerIds(stickers) {
  if (!Array.isArray(stickers)) return [];
  const out = [];
  const seen = new Set();
  for (const item of stickers) {
    const id = Number(item?.id);
    if (!Number.isSafeInteger(id) || id <= 0 || seen.has(id)) continue;
    seen.add(id);
    out.push(id);
  }
  return out;
}

function formatStickerAiFieldValue(val) {
  if (Array.isArray(val)) {
    return val.length > 0 ? val.join("、") : "（空）";
  }
  const s = String(val ?? "").trim();
  return s || "（空）";
}

export function buildStickerAiDiffEntries(before, patch) {
  const entries = [];
  if (!patch || typeof patch !== "object") return entries;
  const beforeObj = before && typeof before === "object" ? before : {};
  for (const field of Object.keys(STICKER_AI_FIELD_LABELS)) {
    if (!Object.prototype.hasOwnProperty.call(patch, field)) continue;
    if (patch[field] === undefined || patch[field] === null) continue;
    entries.push({
      field,
      label: STICKER_AI_FIELD_LABELS[field],
      beforeText: formatStickerAiFieldValue(beforeObj[field]),
      afterText: formatStickerAiFieldValue(patch[field]),
    });
  }
  return entries;
}

export function applyStickerAiUpdatesInPlace(
  currentStickers,
  updatedStickers,
  filterSnap = null
) {
  const list = Array.isArray(currentStickers) ? currentStickers.slice() : [];
  const updatedById = new Map();
  if (Array.isArray(updatedStickers)) {
    for (const item of updatedStickers) {
      if (item && Number.isSafeInteger(item.id)) {
        updatedById.set(item.id, item);
      }
    }
  }
  const updatedIds = [];
  const removedIds = [];
  const next = [];
  for (const existing of list) {
    const replacement = updatedById.get(existing.id);
    if (!replacement) {
      next.push(existing);
      continue;
    }
    if (filterSnap && !matchesStickerFilter(replacement, filterSnap)) {
      removedIds.push(replacement.id);
    } else {
      next.push(replacement);
      updatedIds.push(replacement.id);
    }
  }
  return { stickers: next, updatedIds, removedIds };
}

function _sameStrList(a, b) {
  const la = Array.isArray(a) ? a : [];
  const lb = Array.isArray(b) ? b : [];
  if (la.length !== lb.length) return false;
  for (let i = 0; i < la.length; i += 1) {
    if (la[i] !== lb[i]) return false;
  }
  return true;
}

export function buildSingleStickerUpdatePayload(origSnapshot, formValues) {
  const orig = origSnapshot && typeof origSnapshot === "object" ? origSnapshot : {};
  const form = formValues && typeof formValues === "object" ? formValues : {};
  const payload = {};
  let hasChanges = false;

  const nextDesc = String(form.description ?? "").trim();
  if (nextDesc !== String(orig.description ?? "").trim()) {
    payload.description = nextDesc;
    hasChanges = true;
  }
  const nextCat = String(form.category ?? "").trim();
  if (nextCat !== String(orig.category ?? "").trim()) {
    payload.category = nextCat;
    hasChanges = true;
  }
  const nextOcr = String(form.ocr_text ?? "").trim();
  if (nextOcr !== String(orig.ocr_text ?? "").trim()) {
    payload.ocr_text = nextOcr;
    hasChanges = true;
  }
  const hasMatchedAiTags =
    Array.isArray(orig.aiFilledTags) &&
    typeof form.emotion_tags_text === "string" &&
    form.emotion_tags_text === orig.aiFilledTagsText;
  if (hasMatchedAiTags) {
    if (!_sameStrList(orig.aiFilledTags, orig.emotion_tags)) {
      payload.emotion_tags = orig.aiFilledTags.slice();
      hasChanges = true;
    }
  } else {
    const tagsTextChanged =
      typeof form.emotion_tags_text !== "string" ||
      typeof orig.origTagsText !== "string" ||
      form.emotion_tags_text !== orig.origTagsText;
    if (tagsTextChanged) {
      const nextTags = Array.isArray(form.emotion_tags) ? form.emotion_tags : [];
      if (!_sameStrList(nextTags, orig.emotion_tags)) {
        payload.emotion_tags = nextTags;
        hasChanges = true;
      }
    }
  }
  const hasMatchedAiScenarios =
    Array.isArray(orig.aiFilledScenarios) &&
    typeof form.usage_scenarios_text === "string" &&
    form.usage_scenarios_text === orig.aiFilledScenariosText;
  if (hasMatchedAiScenarios) {
    if (!_sameStrList(orig.aiFilledScenarios, orig.usage_scenarios)) {
      payload.usage_scenarios = orig.aiFilledScenarios.slice();
      hasChanges = true;
    }
  } else {
    const scenariosTextChanged =
      typeof form.usage_scenarios_text !== "string" ||
      typeof orig.origScenariosText !== "string" ||
      form.usage_scenarios_text !== orig.origScenariosText;
    if (scenariosTextChanged) {
      const nextSc = Array.isArray(form.usage_scenarios)
        ? form.usage_scenarios
        : [];
      if (!_sameStrList(nextSc, orig.usage_scenarios)) {
        payload.usage_scenarios = nextSc;
        hasChanges = true;
      }
    }
  }
  if (typeof form.enabled === "boolean" && form.enabled !== Boolean(orig.enabled)) {
    payload.enabled = form.enabled;
    hasChanges = true;
  }
  const rev = String(orig.revision || "").trim();
  if (hasChanges && rev) {
    payload.expected_revision = rev;
  }
  return { payload, hasChanges };
}

export function isStickerListSyncedWithFilter(
  loaded,
  lastFilterKey,
  currentFilterKey,
  loading = false
) {
  return Boolean(loaded) && !loading && String(lastFilterKey || "") === String(currentFilterKey || "");
}

export function mergeStickerAiFollowupBatch(prevItems, prevSelectedIds, batchItems) {
  const nextItems = Array.isArray(prevItems) ? prevItems.slice() : [];
  const nextSelected = new Set(prevSelectedIds instanceof Set ? prevSelectedIds : []);
  const indexById = new Map();
  for (let i = 0; i < nextItems.length; i += 1) {
    indexById.set(nextItems[i].id, i);
  }
  if (Array.isArray(batchItems)) {
    for (const item of batchItems) {
      if (!item || !Number.isSafeInteger(item.id)) continue;
      if (indexById.has(item.id)) {
        const prevIdx = indexById.get(item.id);
        const prevItem = nextItems[prevIdx];
        nextItems[prevIdx] = item;
        if (item.unchanged) {
          nextSelected.delete(item.id);
        } else if (prevItem && prevItem.unchanged) {
          nextSelected.add(item.id);
        }
        // If previously changed and still changed, preserve user's existing selection!
      } else {
        indexById.set(item.id, nextItems.length);
        nextItems.push(item);
        if (item.unchanged) {
          nextSelected.delete(item.id);
        } else {
          nextSelected.add(item.id);
        }
      }
    }
  }
  return { items: nextItems, selectedIds: nextSelected };
}

export function isImeComposingKeyEvent(ev) {
  if (!ev) return false;
  return Boolean(ev.isComposing || ev.keyCode === 229 || ev.key === "Process");
}

export function shouldSubmitOnEnterKey(ev, { multiline = false } = {}) {
  if (!ev || isImeComposingKeyEvent(ev)) return false;
  if (ev.key !== "Enter") return false;
  if (ev.altKey || ev.ctrlKey || ev.metaKey) return false;
  if (multiline && ev.shiftKey) return false;
  if (!multiline && ev.shiftKey) return false;
  return true;
}

export function buildStickerAiSummaryText({
  checkedCount = 0,
  changedCount = 0,
  unchangedCount = 0,
  errorCount = 0,
} = {}) {
  const base = `共检查 ${checkedCount} 张 · 建议修改 ${changedCount} 张 · 无需修改 ${unchangedCount} 张`;
  return errorCount > 0 ? `${base} · 异常 ${errorCount} 张` : base;
}

export function getEffectiveStickerAiPatch(item, editedPatches) {
  if (
    item &&
    Number.isSafeInteger(item.id) &&
    editedPatches instanceof Map &&
    editedPatches.has(item.id)
  ) {
    return editedPatches.get(item.id) || {};
  }
  return item && item.patch && typeof item.patch === "object" ? item.patch : {};
}

export function resolveStickerAiCardDraftValues(item, editedPatches, editedDrafts) {
  if (
    item &&
    Number.isSafeInteger(item.id) &&
    editedDrafts instanceof Map &&
    editedDrafts.has(item.id)
  ) {
    const saved = editedDrafts.get(item.id) || {};
    return {
      description: String(saved.description ?? ""),
      category: String(saved.category ?? ""),
      ocr_text: String(saved.ocr_text ?? ""),
      emotion_tags_text: String(saved.emotion_tags ?? ""),
      usage_scenarios_text: String(saved.usage_scenarios ?? ""),
    };
  }
  const effPatch = getEffectiveStickerAiPatch(item, editedPatches);
  const beforeObj = item && item.before && typeof item.before === "object" ? item.before : {};
  const tagsArr = Array.isArray(effPatch.emotion_tags)
    ? effPatch.emotion_tags
    : Array.isArray(beforeObj.emotion_tags)
      ? beforeObj.emotion_tags
      : [];
  const scArr = Array.isArray(effPatch.usage_scenarios)
    ? effPatch.usage_scenarios
    : Array.isArray(beforeObj.usage_scenarios)
      ? beforeObj.usage_scenarios
      : [];
  return {
    description:
      effPatch.description !== undefined
        ? String(effPatch.description)
        : String(beforeObj.description || ""),
    category:
      effPatch.category !== undefined
        ? String(effPatch.category)
        : String(beforeObj.category || ""),
    ocr_text:
      effPatch.ocr_text !== undefined
        ? String(effPatch.ocr_text)
        : String(beforeObj.ocr_text || ""),
    emotion_tags_text: tagsArr.join("、"),
    usage_scenarios_text: scArr.join("、"),
  };
}

export function buildEditedStickerAiPatch(before, draftValues) {
  const beforeObj = before && typeof before === "object" ? before : {};
  const draft = draftValues && typeof draftValues === "object" ? draftValues : {};
  const errors = [];
  const patch = {};

  const desc = String(draft.description ?? "").trim();
  if (desc.length > STICKER_AI_FIELD_LIMITS.description) {
    errors.push(`描述不能超过 ${STICKER_AI_FIELD_LIMITS.description} 字。`);
  } else if (desc !== String(beforeObj.description ?? "").trim()) {
    patch.description = desc;
  }

  const category = String(draft.category ?? "").trim();
  if (category.length > STICKER_AI_FIELD_LIMITS.category) {
    errors.push(`分类不能超过 ${STICKER_AI_FIELD_LIMITS.category} 字。`);
  } else if (category !== String(beforeObj.category ?? "").trim()) {
    patch.category = category;
  }

  const ocrText = String(draft.ocr_text ?? "").trim();
  if (ocrText.length > STICKER_AI_FIELD_LIMITS.ocr_text) {
    errors.push(`图内配字不能超过 ${STICKER_AI_FIELD_LIMITS.ocr_text} 字。`);
  } else if (ocrText !== String(beforeObj.ocr_text ?? "").trim()) {
    patch.ocr_text = ocrText;
  }

  const rawTags = Array.isArray(draft.emotion_tags)
    ? draft.emotion_tags
    : splitStickerTags(draft.emotion_tags ?? "");
  const emotionTags = [];
  const seenTags = new Set();
  for (const t of rawTags) {
    const cleaned = String(t || "").trim();
    if (!cleaned || seenTags.has(cleaned)) continue;
    if (cleaned.length > STICKER_AI_FIELD_LIMITS.emotion_tag_len) {
      errors.push(
        `情绪标签「${cleaned}」不能超过 ${STICKER_AI_FIELD_LIMITS.emotion_tag_len} 字。`
      );
      continue;
    }
    seenTags.add(cleaned);
    emotionTags.push(cleaned);
  }
  if (emotionTags.length > STICKER_AI_FIELD_LIMITS.emotion_tags_count) {
    errors.push(
      `情绪标签不能超过 ${STICKER_AI_FIELD_LIMITS.emotion_tags_count} 个。`
    );
  } else if (!_sameStrList(emotionTags, beforeObj.emotion_tags)) {
    patch.emotion_tags = emotionTags;
  }

  const rawScenarios = Array.isArray(draft.usage_scenarios)
    ? draft.usage_scenarios
    : splitStickerTags(draft.usage_scenarios ?? "");
  const usageScenarios = [];
  const seenSc = new Set();
  for (const s of rawScenarios) {
    const cleaned = String(s || "").trim();
    if (!cleaned || seenSc.has(cleaned)) continue;
    if (cleaned.length > STICKER_AI_FIELD_LIMITS.usage_scenario_len) {
      errors.push(
        `适用场景「${cleaned}」不能超过 ${STICKER_AI_FIELD_LIMITS.usage_scenario_len} 字。`
      );
      continue;
    }
    seenSc.add(cleaned);
    usageScenarios.push(cleaned);
  }
  if (usageScenarios.length > STICKER_AI_FIELD_LIMITS.usage_scenarios_count) {
    errors.push(
      `适用场景不能超过 ${STICKER_AI_FIELD_LIMITS.usage_scenarios_count} 个。`
    );
  } else if (!_sameStrList(usageScenarios, beforeObj.usage_scenarios)) {
    patch.usage_scenarios = usageScenarios;
  }

  return {
    patch,
    errors,
    unchanged: Object.keys(patch).length === 0,
  };
}

export function formatStickerAiHttpError(
  status,
  detail,
  fallback = "请求失败，请稍后重试。"
) {
  const cleanDetail = String(detail || "").trim();
  if (cleanDetail) return cleanDetail;
  if (status === 409) {
    return "该表情包在编辑期间已被其他操作修改（409 冲突），请刷新后重试。";
  }
  if (status === 422) {
    return "提交的参数格式或长度不符合校验规则（422），请检查后重试。";
  }
  if (status === 503) {
    return "AI 服务当前不可用（503），请检查模型 API Key 与配置。";
  }
  if (status >= 500) {
    return `服务端处理异常（${status}），请稍后重试。`;
  }
  return fallback;
}

const JARGON_KB_BASIS_LABELS = {
  usage: "群内复用",
  anchor: "原话锚点",
  web: "联网查证",
  manual: "手动录入",
};

export function formatJargonBadges(item) {
  const j = item || {};
  const isKb = j.source === "kb" || typeof j.verified === "boolean";
  if (isKb) {
    const badges = [
      j.verified
        ? { text: "已核实", cls: "persona-badge badge-success" }
        : { text: "候选中", cls: "pill" },
    ];
    const basisKey = String(j.basis || "").trim().toLowerCase();
    if (basisKey && Object.prototype.hasOwnProperty.call(JARGON_KB_BASIS_LABELS, basisKey)) {
      badges.push({ text: JARGON_KB_BASIS_LABELS[basisKey], cls: "pill" });
    }
    const evCount = Math.max(0, Number(j.evidence_count ?? 0) || 0);
    const speakers = Math.max(0, Number(j.distinct_speakers ?? 0) || 0);
    const evText =
      speakers > 0 ? `证据 ×${evCount} · ${speakers} 人提及` : `证据 ×${evCount}`;
    badges.push({ text: evText, cls: "pill mono" });
    return badges;
  }
  return [
    {
      text: `置信度 ${Math.round(Number(j.confidence || 0) * 100)}%`,
      cls: "pill mono",
    },
    { text: `证据 ×${j.evidence_count ?? 1}`, cls: "pill mono" },
  ];
}

export function localizeValidationError(err) {
  const rawMsg = String(err?.msg ?? "").trim();
  const errType = String(err?.type ?? "");

  if (rawMsg && CJK_RE.test(rawMsg)) {
    return errType === "value_error"
      ? rawMsg.replace(/^Value error,\s*/i, "")
      : rawMsg;
  }

  if (errType === "extra_forbidden") {
    return "不允许包含未定义的配置项";
  }
  if (errType === "missing") {
    return "缺少必填配置项";
  }
  if (
    errType === "int_parsing" ||
    errType === "int_type" ||
    errType === "int_from_float"
  ) {
    return "请输入有效的整数";
  }
  if (errType === "float_parsing" || errType === "float_type") {
    return "请输入有效的数字";
  }
  if (errType === "finite_number") {
    return "必须是有限数字（不允许 NaN 或 Infinity）";
  }
  if (errType === "bool_parsing" || errType === "bool_type") {
    return "必须是布尔值（启用或关闭）";
  }
  if (errType === "string_type") {
    return "必须是字符串";
  }
  if (errType === "path_type") {
    return "请输入有效的文件路径";
  }
  if (errType === "list_type") {
    return "必须是列表";
  }
  if (errType === "dict_type" || errType === "model_type") {
    return "必须是 JSON 对象";
  }
  if (errType === "literal_error") {
    const match = rawMsg.match(/^Input should be (.+)$/);
    if (match) {
      const formatted = match[1]
        .replace(/,\s+/g, "、")
        .replace(/\s+or\s+/g, " 或 ");
      return `取值无效，可选值：${formatted}`;
    }
    return "取值不在允许的枚举范围内";
  }
  if (errType === "greater_than") {
    const match = rawMsg.match(/greater than ([^\s]+)/);
    return match ? `数值必须大于 ${match[1]}` : "数值过小";
  }
  if (errType === "greater_than_equal") {
    const match = rawMsg.match(/greater than or equal to ([^\s]+)/);
    return match ? `数值必须大于等于 ${match[1]}` : "数值过小";
  }
  if (errType === "less_than") {
    const match = rawMsg.match(/less than ([^\s]+)/);
    return match ? `数值必须小于 ${match[1]}` : "数值过大";
  }
  if (errType === "less_than_equal") {
    const match = rawMsg.match(/less than or equal to ([^\s]+)/);
    return match ? `数值必须小于等于 ${match[1]}` : "数值过大";
  }
  if (errType === "value_error") {
    if (rawMsg.includes("Invalid IANA timezone")) {
      return "无效的 IANA 时区名称（例如 Asia/Shanghai、UTC）";
    }
    if (rawMsg.includes("window_keep_messages must be strictly less than")) {
      return "滚动后保留消息数必须严格小于上下文窗口最大消息数";
    }
    if (
      rawMsg.includes("group_idle_timeout_minutes must be strictly less than")
    ) {
      return "群聊冷场空闲阈值（分钟）必须严格小于群聊硬切分超时（小时）";
    }
    if (
      rawMsg.includes("private_idle_timeout_minutes must be strictly less than")
    ) {
      return "私聊冷场空闲阈值（分钟）必须严格小于私聊硬切分超时（小时）";
    }
    const cleaned = rawMsg.replace(/^Value error,\s*/i, "");
    return cleaned ? `值校验失败：${cleaned}` : "值校验失败";
  }
  return rawMsg ? `校验失败：${rawMsg}` : "配置值无效";
}

export function deepClone(value) {
  return JSON.parse(JSON.stringify(value));
}

export function valuesEqual(a, b) {
  if (a === undefined || b === undefined) {
    return a === b;
  }
  return JSON.stringify(a) === JSON.stringify(b);
}

export function isTextareaField(schema, fieldKey, currentValue) {
  if (schema?.x_widget === "textarea") {
    return true;
  }
  const strVal = currentValue == null ? "" : String(currentValue);
  return fieldKey === "prompt" || strVal.includes("\n") || strVal.length > 100;
}

export function getTextareaRows(schema) {
  const rows = Number(schema?.x_rows);
  return Number.isInteger(rows) && rows > 0 ? rows : 4;
}

export function pathKey(path) {
  return path.map(String).join(".");
}

export function getValueAtPath(obj, path) {
  let cur = obj;
  for (const key of path) {
    if (cur == null || typeof cur !== "object") {
      return undefined;
    }
    cur = cur[key];
  }
  return cur;
}

export function setValueAtPath(obj, path, value) {
  let cur = obj;
  for (let i = 0; i < path.length - 1; i += 1) {
    const key = path[i];
    if (cur[key] == null || typeof cur[key] !== "object") {
      cur[key] = {};
    }
    cur = cur[key];
  }
  cur[path[path.length - 1]] = value;
}

export function resolveRef(node, rootSchema) {
  if (!node || typeof node !== "object") {
    return {};
  }
  if (!node.$ref) {
    return node;
  }
  const ref = String(node.$ref);
  let target = null;
  if (ref.startsWith("#/$defs/")) {
    const defName = ref.slice("#/$defs/".length);
    target = rootSchema?.$defs?.[defName] || null;
  } else if (ref.startsWith("#/definitions/")) {
    const defName = ref.slice("#/definitions/".length);
    target = rootSchema?.definitions?.[defName] || null;
  }
  if (!target) {
    return node;
  }
  const resolved = resolveRef(target, rootSchema);
  const { $ref: _ignored, ...overlay } = node;
  return { ...resolved, ...overlay };
}

export function unwrapSchema(rawNode, rootSchema) {
  let node = resolveRef(rawNode, rootSchema);
  let nullable = false;

  const variants = node.anyOf || node.oneOf;
  if (Array.isArray(variants) && variants.length > 0) {
    const nonNull = [];
    for (const branch of variants) {
      const resolvedBranch = resolveRef(branch, rootSchema);
      if (resolvedBranch.type === "null") {
        nullable = true;
      } else {
        nonNull.push(resolvedBranch);
      }
    }
    if (nonNull.length === 1) {
      const { anyOf: _a, oneOf: _o, ...meta } = node;
      node = { ...nonNull[0], ...meta };
    }
  }

  return { schema: node, nullable };
}

export function defaultValueForNonScalarNullable(schema, rootSchema) {
  if (schema?.default !== undefined && schema?.default !== null) {
    return deepClone(schema.default);
  }
  if (schema?.type === "array") {
    return [];
  }
  if (schema?.type === "object") {
    if (schema.properties && typeof schema.properties === "object") {
      const out = {};
      for (const [key, rawChild] of Object.entries(schema.properties)) {
        const { schema: childSchema } = unwrapSchema(rawChild, rootSchema);
        if (childSchema.default !== undefined) {
          out[key] = deepClone(childSchema.default);
        }
      }
      return out;
    }
    return {};
  }
  return {};
}

export function parseNumberInput(
  rawValue,
  schemaType,
  { nullable = false, badInput = false } = {}
) {
  if (badInput) {
    return { ok: false, error: "请输入有效的数字。" };
  }
  const trimmed = String(rawValue ?? "").trim();
  if (trimmed === "") {
    if (nullable) {
      return { ok: true, value: null };
    }
    return { ok: false, error: "此项为必填数字。" };
  }
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed)) {
    return { ok: false, error: "必须是有限数字。" };
  }
  if (schemaType === "integer" && !Number.isInteger(parsed)) {
    return { ok: false, error: "必须是整数。" };
  }
  return { ok: true, value: parsed };
}

export function parseListItemValue(rawValue, itemType) {
  if (itemType === "integer" || itemType === "number") {
    return parseNumberInput(rawValue, itemType, { nullable: false, badInput: false });
  }
  return { ok: true, value: String(rawValue ?? "") };
}

export function serializeStringInput(rawValue, nullable) {
  const str = String(rawValue ?? "");
  return nullable && str === "" ? null : str;
}

export function serializeNullableEnumSelect(selectedIndex, enumValues) {
  if (selectedIndex <= 0) {
    return null;
  }
  return enumValues[selectedIndex - 1];
}

export function serializeNullableBoolSelect(selectedValue) {
  if (selectedValue === "") {
    return null;
  }
  return selectedValue === "true";
}

export function validateKeyValueEntries(entries) {
  const out = {};
  for (const entry of entries) {
    const key = String(entry?.key ?? "").trim();
    const val = String(entry?.value ?? "");
    if (!key) {
      if (val !== "") {
        return {
          ok: false,
          error: "已填写键值时，键名不能为空。",
        };
      }
      continue;
    }
    if (Object.prototype.hasOwnProperty.call(out, key)) {
      return {
        ok: false,
        error: `键名「${key}」重复。`,
      };
    }
    out[key] = val;
  }
  return { ok: true, value: out };
}

export function getEffectiveValue(draftConfig, defaultsConfig, path, schema) {
  const draftVal = getValueAtPath(draftConfig, path);
  if (draftVal !== undefined) {
    return draftVal;
  }
  const defaultVal = getValueAtPath(defaultsConfig, path);
  if (defaultVal !== undefined) {
    return defaultVal;
  }
  if (schema && schema.default !== undefined) {
    return schema.default;
  }
  return undefined;
}

export function collectRootAndUnknownErrors(errorsByPath, rootSchema) {
  const knownSections = new Set(Object.keys(rootSchema?.properties || {}));
  const messages = [];
  for (const [key, list] of errorsByPath.entries()) {
    if (key === "") {
      messages.push(...list);
    } else {
      const top = key.split(".")[0];
      if (!knownSections.has(top)) {
        for (const msg of list) {
          messages.push(`${key}: ${msg}`);
        }
      }
    }
  }
  return messages;
}

export function isRenderedFieldPath(restSegments, parentSchema, rootSchema) {
  if (restSegments.length === 0) {
    return false;
  }
  const [head, ...tail] = restSegments;
  const props = parentSchema?.properties;
  if (!props || !Object.prototype.hasOwnProperty.call(props, head)) {
    return false;
  }
  const { schema: childSchema } = unwrapSchema(props[head], rootSchema);
  if (childSchema.type === "object" && childSchema.properties) {
    if (tail.length === 0) {
      return true;
    }
    return isRenderedFieldPath(tail, childSchema, rootSchema);
  }
  // Leaf field (scalar, array, or additionalProperties object) displays itself and descendants
  return true;
}

export function hasErrorsUnderPath(pathPrefix, errorsByPath, widgetParseErrors) {
  const dot = `${pathPrefix}.`;
  for (const key of errorsByPath.keys()) {
    if (key === pathPrefix || key.startsWith(dot)) {
      return true;
    }
  }
  for (const key of widgetParseErrors.keys()) {
    if (key === pathPrefix || key.startsWith(dot)) {
      return true;
    }
  }
  return false;
}

export function countCustomizedFields(
  schema,
  draftConfig,
  defaultsConfig,
  rootSchema,
  prefixPath = []
) {
  if (!schema?.properties || !defaultsConfig) {
    return 0;
  }
  let count = 0;
  for (const [childKey, rawChild] of Object.entries(schema.properties)) {
    const childPath = [...prefixPath, childKey];
    const { schema: childSchema } = unwrapSchema(rawChild, rootSchema);
    if (childSchema.type === "object" && childSchema.properties) {
      count += countCustomizedFields(
        childSchema,
        draftConfig,
        defaultsConfig,
        rootSchema,
        childPath
      );
    } else {
      const defaultVal = getValueAtPath(defaultsConfig, childPath);
      if (defaultVal === undefined) continue;
      const currentVal = getEffectiveValue(
        draftConfig,
        defaultsConfig,
        childPath,
        childSchema
      );
      if (!valuesEqual(currentVal, defaultVal)) {
        count += 1;
      }
    }
  }
  return count;
}

export function countCustomizedEntries(
  entries,
  draftConfig,
  defaultsConfig,
  rootSchema,
  parentPath = []
) {
  if (!defaultsConfig) return 0;
  let count = 0;
  for (const [fieldKey, rawField] of entries) {
    const childPath = [...parentPath, fieldKey];
    const { schema: childSchema } = unwrapSchema(rawField, rootSchema);
    if (childSchema.type === "object" && childSchema.properties) {
      count += countCustomizedFields(
        childSchema,
        draftConfig,
        defaultsConfig,
        rootSchema,
        childPath
      );
    } else {
      const defaultVal = getValueAtPath(defaultsConfig, childPath);
      if (defaultVal === undefined) continue;
      const currentVal = getEffectiveValue(
        draftConfig,
        defaultsConfig,
        childPath,
        childSchema
      );
      if (!valuesEqual(currentVal, defaultVal)) {
        count += 1;
      }
    }
  }
  return count;
}

export const SETTINGS_CATEGORY_GROUPS = [
  { id: "connection", label: "连接与权限", keys: ["access", "napcat", "webui"] },
  {
    id: "models",
    label: "模型与服务",
    keys: ["llm", "vision", "embedding", "jev", "director", "web_search"],
  },
  { id: "conversation", label: "对话与记忆", keys: ["gate", "session", "memory", "kb"] },
  {
    id: "companion",
    label: "陪伴与主动行为",
    keys: ["stickers", "poke", "proactive", "diary", "signature", "affinity", "sleep"],
  },
  { id: "storage", label: "存储与可观测性", keys: ["db", "logging", "trace"] },
];

export function groupSchemaSections(schema) {
  const properties = schema?.properties || {};
  const available = new Set(Object.keys(properties));
  const assigned = new Set();
  const groups = [];
  for (const group of SETTINGS_CATEGORY_GROUPS) {
    const keys = group.keys.filter((k) => {
      if (!available.has(k) || assigned.has(k)) return false;
      assigned.add(k);
      return true;
    });
    if (keys.length > 0) {
      groups.push({ id: group.id, label: group.label, keys });
    }
  }
  const extraKeys = Object.keys(properties).filter((k) => !assigned.has(k));
  if (extraKeys.length > 0) {
    groups.push({ id: "other", label: "其他设置", keys: extraKeys });
  }
  return groups;
}

export function getDefaultSettingsSection(schema) {
  const groups = groupSchemaSections(schema);
  if (groups.length > 0 && groups[0].keys.length > 0) {
    return groups[0].keys[0];
  }
  const sectionKeys = Object.keys(schema?.properties || {});
  return sectionKeys[0] || null;
}

export function partitionSectionFields(fields, rootSchema) {
  const regularEntries = [];
  const collapsedLeafEntries = [];
  for (const entry of Object.entries(fields || {})) {
    const [, rawField] = entry;
    const { schema: childSchema } = unwrapSchema(rawField, rootSchema);
    const isNestedModel = Boolean(
      childSchema.type === "object" && childSchema.properties
    );
    if (!isNestedModel && childSchema.x_collapsed === true) {
      collapsedLeafEntries.push(entry);
    } else {
      regularEntries.push(entry);
    }
  }
  return { regularEntries, collapsedLeafEntries };
}

export function collectUnmatchedSectionErrors(
  sectionKey,
  sectionSchema,
  rootSchema,
  errorsByPath
) {
  const messages = [];
  for (const [key, list] of errorsByPath.entries()) {
    if (key === sectionKey) {
      messages.push(...list);
    } else if (key.startsWith(`${sectionKey}.`)) {
      const rest = key.slice(sectionKey.length + 1).split(".");
      if (!isRenderedFieldPath(rest, sectionSchema, rootSchema)) {
        for (const msg of list) {
          messages.push(`${key}: ${msg}`);
        }
      }
    }
  }
  return messages;
}

export function collectLeafFieldErrors(
  fieldPathKey,
  errorsByPath,
  widgetParseErrors,
  includeDescendants = true
) {
  const messages = [];
  const prefix = `${fieldPathKey}.`;

  for (const [key, list] of errorsByPath.entries()) {
    if (key === fieldPathKey) {
      messages.push(...list);
    } else if (includeDescendants && key.startsWith(prefix)) {
      const sub = key.slice(prefix.length);
      for (const msg of list) {
        messages.push(`[${sub}] ${msg}`);
      }
    }
  }

  for (const [key, msg] of widgetParseErrors.entries()) {
    if (key === fieldPathKey) {
      messages.push(msg);
    } else if (includeDescendants && key.startsWith(prefix)) {
      const sub = key.slice(prefix.length);
      messages.push(`[${sub}] ${msg}`);
    }
  }

  return messages;
}

/* ---------- Persona Pure Helpers ---------- */

const MAX_PERSONA_ID_LENGTH = 64;

export function groupDialogsIntoPairs(beginDialogs) {
  const list = Array.isArray(beginDialogs) ? beginDialogs : [];
  const pairs = [];
  for (let i = 0; i + 1 < list.length; i += 2) {
    pairs.push({
      user: String(list[i] ?? ""),
      assistant: String(list[i + 1] ?? ""),
    });
  }
  return pairs;
}

export function flattenDialogPairs(pairs) {
  const list = Array.isArray(pairs) ? pairs : [];
  const out = [];
  for (let i = 0; i < list.length; i += 1) {
    const userText = String(list[i]?.user ?? "").trim();
    const assistantText = String(list[i]?.assistant ?? "").trim();
    if (!userText && !assistantText) {
      continue;
    }
    if (!userText || !assistantText) {
      return {
        ok: false,
        error: `第 ${i + 1} 组预设示范对话必须同时填写「用户示范消息」和「助手示范回复」。`,
      };
    }
    out.push(userText, assistantText);
  }
  return { ok: true, value: out };
}

export function validatePersonaIdClient(rawId) {
  const pid = String(rawId ?? "").trim();
  if (!pid) {
    return { ok: false, error: "人格 ID 不能为空。" };
  }
  if (pid.length > MAX_PERSONA_ID_LENGTH) {
    return {
      ok: false,
      error: `人格 ID 长度不能超过 ${MAX_PERSONA_ID_LENGTH} 个字符。`,
    };
  }
  if (
    pid === "." ||
    pid === ".." ||
    pid.includes("..") ||
    pid.includes("/") ||
    pid.includes("\\") ||
    pid.includes("\x00") ||
    /[\x00-\x1f\x7f]/.test(pid)
  ) {
    return {
      ok: false,
      error: "人格 ID 不能包含路径分隔符（/、\\）、.. 或控制字符。",
    };
  }
  return { ok: true, value: pid };
}

export function validatePersonaDraft({
  persona_id,
  system_prompt,
  pairs,
  custom_error_message,
  director_persona_card,
  isEdit = false,
}) {
  let pid = String(persona_id ?? "").trim();
  if (!isEdit) {
    const idCheck = validatePersonaIdClient(pid);
    if (!idCheck.ok) {
      return idCheck;
    }
    pid = idCheck.value;
  }
  const prompt = String(system_prompt ?? "").trim();
  if (!prompt) {
    return { ok: false, error: "系统提示词不能为空。" };
  }
  const dialogCheck = flattenDialogPairs(pairs);
  if (!dialogCheck.ok) {
    return dialogCheck;
  }
  return {
    ok: true,
    value: {
      persona_id: pid,
      system_prompt: prompt,
      begin_dialogs: dialogCheck.value,
      custom_error_message: String(custom_error_message ?? "").trim(),
      director_persona_card: String(director_persona_card ?? "").trim(),
    },
  };
}

export function serializePersonaExport(persona) {
  return {
    persona_id: String(persona?.persona_id ?? "").trim(),
    system_prompt: String(persona?.system_prompt ?? ""),
    begin_dialogs: Array.isArray(persona?.begin_dialogs)
      ? persona.begin_dialogs.map((item) => String(item))
      : [],
    custom_error_message: String(persona?.custom_error_message ?? ""),
    director_persona_card: String(persona?.director_persona_card ?? ""),
  };
}

export function parsePersonaImportJson(rawText) {
  let parsed;
  try {
    parsed = JSON.parse(String(rawText ?? ""));
  } catch (err) {
    return {
      ok: false,
      error: `导入文件不是合法的 JSON：${err instanceof Error ? err.message : "解析失败"}`,
    };
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { ok: false, error: "导入的人格 JSON 必须是一个对象（{ ... }）。" };
  }
  const idCheck = validatePersonaIdClient(parsed.persona_id);
  if (!idCheck.ok) {
    return idCheck;
  }
  if (typeof parsed.system_prompt !== "string" || !parsed.system_prompt.trim()) {
    return { ok: false, error: "导入的人格缺少有效的系统提示词（system_prompt）。" };
  }
  const rawDialogs = parsed.begin_dialogs === undefined ? [] : parsed.begin_dialogs;
  if (!Array.isArray(rawDialogs)) {
    return { ok: false, error: "导入的 begin_dialogs 必须是字符串数组。" };
  }
  if (rawDialogs.length % 2 !== 0) {
    return {
      ok: false,
      error: "导入的 begin_dialogs 必须成对出现（长度必须为偶数）。",
    };
  }
  const cleanedDialogs = [];
  for (let i = 0; i < rawDialogs.length; i += 1) {
    if (typeof rawDialogs[i] !== "string" || !rawDialogs[i].trim()) {
      return {
        ok: false,
        error: `导入的 begin_dialogs 第 ${i + 1} 条必须是非空字符串。`,
      };
    }
    cleanedDialogs.push(rawDialogs[i].trim());
  }
  const customErr =
    parsed.custom_error_message === undefined || parsed.custom_error_message === null
      ? ""
      : typeof parsed.custom_error_message === "string"
        ? parsed.custom_error_message.trim()
        : null;
  if (customErr === null) {
    return { ok: false, error: "导入的 custom_error_message 必须是字符串。" };
  }
  const directorCard =
    parsed.director_persona_card === undefined || parsed.director_persona_card === null
      ? ""
      : typeof parsed.director_persona_card === "string"
        ? parsed.director_persona_card.trim()
        : null;
  if (directorCard === null) {
    return { ok: false, error: "导入的 director_persona_card 必须是字符串。" };
  }
  return {
    ok: true,
    value: {
      persona_id: idCheck.value,
      system_prompt: parsed.system_prompt.trim(),
      begin_dialogs: cleanedDialogs,
      custom_error_message: customErr,
      director_persona_card: directorCard,
    },
  };
}

export function formatBindingTimestamp(unixSeconds) {
  const ts = Number(unixSeconds);
  if (!Number.isFinite(ts) || ts <= 0) {
    return "--";
  }
  const d = new Date(ts * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

/* ---------- Browser Application State & UI ---------- */

const state = {
  meta: null,
  schema: null,
  defaultsConfig: null,
  savedConfig: null,
  draftConfig: null,
  schemaConfigLoaded: false,
  schemaConfigPromise: null,
  dryRunLoaded: false,
  configExists: true,
  corruptedRecovery: null, // { detail, errors } when disk config is invalid
  activeSection: null,
  activePage: "overview", // "overview" | "chats" | "personas" | "stickers" | "diaries" | "memories" | "logs" | "settings"
  settingsSubMode: "visual", // "visual" | "raw"
  searchQuery: "",
  errorsByPath: new Map(), // "a.b.c" -> string[]
  widgetParseErrors: new Map(), // "a.b.c" -> string (live local widget error)
  widgetRawDrafts: new Map(), // "a.b.c" -> raw string / entries preserved across rerenders
  expandedPaths: new Set(), // collapsible details paths opened by the user
  promptModal: null, // active expanded prompt editor session
  personas: [],
  personaBindings: [],
  defaultPersonaId: "default",
  personasLoaded: false,
  personasLoading: false,
  personaModal: null, // { mode: "create" | "edit", originalId, pairs, saving }
  speakerSystemPrompt: {
    loaded: false,
    saving: false,
    content: "",
    defaultContent: "",
    isCustom: false,
    path: "",
  },
  stickers: [],
  stickersLoaded: false,
  stickerVisionAvailable: null,
  stickerAutoCollectDailyUsed: null,
  stickerAutoCollectDailyLimit: null,
  stickerCategories: [],
  stickerCategory: "",
  stickerSource: "",
  stickerSearch: "",
  stickerIncludeDisabled: true,
  stickerImportJob: null,
  stickerImportDrawerOpen: false,
  stickerWasImporting: false,
  stickerPollTimer: null,
  stickerSearchTimer: null,
  stickerModal: null, // { id, saving }
  stickerImageCache: new Map(),
  stickerImageInflight: new Map(),
  stickerImageAbortController: null,
  stickerListAbortController: null,
  stickerLoadSeq: 0,
  stickerLastFilterKey: "",
  stickerListLoading: false,
  stickerInflightIds: new Set(),
  stickerRenderedCount: 0,
  stickerLoadMoreObserver: null,
  stickerBatchMode: false,
  stickerSelectedIds: new Set(),
  stickerLastSelectedId: null,
  stickerActiveTab: "library",
  stickerHotItems: [],
  stickerHotTotalCount: 0,
  stickerHotObsCount: null,
  stickerHotLoaded: false,
  stickerHotLoading: false,
  stickerHotGroupId: "",
  stickerHotStatus: "all",
  stickerHotSort: "seen",
  stickerHotAvailableGroups: [],
  stickerHotPopularEnabled: true,
  stickerHotVisionEnabled: true,
  stickerHotInflightShas: new Set(),
  stickerHotReqSeq: 0,
  stickerHotRenderedCount: 0,
  stickerHotLoadMoreObserver: null,
  diaries: [],
  diariesLoaded: false,
  diariesReqSeq: 0,
  diaryCanGenerate: false,
  selectedDiaryDate: "",
  selectedDiaryDetail: null,
  selectedDiarySessions: [],
  diaryDetailCache: new Map(),
  diaryDetailReqSeq: 0,
  diaryGenerating: false,
  overviewData: null,
  overviewLoaded: false,
  usageWindow: "today", // "today" | "7d" | "30d" | "all"
  usageKind: "all", // "all" | "llm" | "vision" | "embedding" | "jev" | "director"
  usageAgent: "all", // "all" | 8 standard agents
  usagePersona: "all", // "all" | "__global__" | <persona_id>
  usageSession: "all", // "all" | "__global__" | "group:<id>" | "private:<id>"
  usageSubview: "overview", // "overview" | "sessions" | "models"
  usageChartMode: "tokens", // "tokens" | "cache" | "requests"
  usageExpandedAgents: new Set(),
  usageData: null,
  usageLoaded: false,
  usageLoading: false,
  usageReqSeq: 0,
  napcatStatus: null,
  napcatLoading: false,
  napcatStatusInFlight: false,
  napcatBusy: false,
  napcatPollTimer: null,
  napcatQrBlobUrl: null,
  napcatQrUrlKey: "",
  napcatQrReqSeq: 0,
  napcatQrStuck: false,
  napcatQrStuckMessage: "",
  napcatClearAutoLoginOnRestart: false,
  dryRun: false,
  dryRunGroups: [],
  dryRunOverrides: {},
  dryRunPending: false,
  memoriesSubTab: "items", // "items" | "groups" | "jargon" | "users"
  memoriesData: null,
  memoriesLoaded: false,
  memoriesReqSeq: 0,
  memoriesFilterTimer: null,
  memoriesGroupOnlyProfiled: true,
  memoriesGroupOnlyRel: false,
  logsSubTab: "runtime", // "runtime" | "traces"
  logsAutoRefresh: false,
  logsPollTimer: null,
  logsFilterTimer: null,
  logsItems: [],
  logsSource: "",
  logsFilePath: "",
  tracesEntries: [],
  tracesStats: null,
  tracesEnabled: true,
  avatarCache: new Map(),
  avatarInflight: new Map(),
  mediaCache: new Map(),
  mediaInflight: new Map(),
  chatTypeFilter: "all", // "all" | "group" | "private"
  chatSessionQuery: "",
  chatSessionSearchTimer: null,
  chatSessions: [],
  chatActiveSessionKey: "",
  chatActiveSession: null,
  chatBotName: "Spectra",
  chatBotSelfId: null,
  chatMessages: [],
  chatEpisodes: [],
  chatTopicsMap: new Map(),
  chatTopicFilter: null,
  chatTopicsSignature: "",
  chatHasMore: false,
  chatOldestId: null,
  chatTracesById: new Map(),
  chatTracesByMsgId: new Map(),
  chatCallBadgesByTraceId: new Map(),
  chatMsgQuery: "",
  chatMsgSearchTimer: null,
  chatFilterBotOnly: false,
  chatCallFilter: "all", // "all" | "has_calls" | "errors"
  chatSubview: "stream", // "stream" | "bg"
  chatBgCalls: [],
  chatBgLoading: false,
  chatBgReqSeq: 0,
  chatSelectedTraceId: "",
  chatDrawerMode: "trace", // "trace" | "profile"
  chatDrawerTab: "calls", // "calls" | "pipeline"
  chatSelectedCallId: null,
  chatTracePayloadCache: new Map(),
  chatDrawerLoading: false,
  chatProfileReqSeq: 0,
  profilePopoverReqSeq: 0,
  profilePopoverOpen: false,
  chatLoadingMore: false,
  chatMsgsLoading: false,
  chatSessionsReqSeq: 0,
  chatMsgsReqSeq: 0,
  chatAutoRefresh: true,
  chatPollTimer: null,
  chatPollInFlight: false,
  chatUnreadNewCount: 0,
  chatSessionsSignature: "",
  chatReplayRunId: null,
  chatReplayRunMeta: null,
  evalDatasets: [],
  evalRuns: [],
  evalLoading: false,
  evalSelectedRunIds: [],
  evalCompareOpen: false,
  mcModalOpen: false,
  mcModalSource: "", // "trace" | "detail"
  mcModalCalls: [],
  mcModalActiveId: null,
  mcModalTitle: "",
  mcModalLoading: false,
  mcModalReqSeq: 0,
  mcPageScope: "all", // "all" | "bg" | "errors"
  mcPageScene: "",
  mcPageSession: "",
  mcPageCalls: [],
  mcPageHasMore: false,
  mcPageNextBeforeId: null,
  mcPageLoading: false,
  mcPageReqSeq: 0,
  mcPageFilterTimer: null,
  charKbItems: [],
  charKbTotal: 0,
  charKbStats: null,
  charKbPipeline: null,
  charKbQuery: "",
  charKbStatus: "",
  charKbSource: "",
  charKbLoading: false,
  charKbError: "",
  charKbReqSeq: 0,
  charKbSearchTimer: null,
  charKbModal: null, // null | { mode: "create" | "edit", charId: string }
  charKbSaving: false,
  charKbInvestigateOpen: false,
  charKbInvestigating: false,
  charKbInvReqSeq: 0,
  charKbLastFocusEl: null,
  rawErrors: [],
  saving: false,
  restartRequired: false,
  dirty: false,
};

let els = {};

function initElements() {
  els = {
    appRail: document.getElementById("app-rail"),
    appRailBackdrop: document.getElementById("app-rail-backdrop"),
    settingsTopbar: document.querySelector(".settings-topbar"),
    topbarSearchWrap: document.getElementById("topbar-search-wrap"),
    metaVersion: document.getElementById("meta-version"),
    metaStatus: document.getElementById("meta-status"),
    metaStatusText: document.getElementById("meta-status-text"),
    metaConfigPath: document.getElementById("meta-config-path"),
    searchInput: document.getElementById("search-input"),
    searchClear: document.getElementById("search-clear"),
    dirtyIndicator: document.getElementById("dirty-indicator"),
    navDirtyDot: document.getElementById("nav-dirty-dot"),
    modeOverview: document.getElementById("mode-overview"),
    modeChats: document.getElementById("mode-chats"),
    modeEvalReplay: document.getElementById("mode-eval-replay"),
    modePersonas: document.getElementById("mode-personas"),
    modeModelPresets: document.getElementById("mode-model-presets"),
    modeStickers: document.getElementById("mode-stickers"),
    modeDiaries: document.getElementById("mode-diaries"),
    modeMemories: document.getElementById("mode-memories"),
    modeCharacterKb: document.getElementById("mode-character-kb"),
    modeKb: document.getElementById("mode-kb"),
    modeLogs: document.getElementById("mode-logs"),
    modeUsage: document.getElementById("mode-usage"),
    modeModelCalls: document.getElementById("mode-model-calls"),
    modeSettings: document.getElementById("mode-settings"),
    modeVisual: document.getElementById("mode-visual"),
    modeRaw: document.getElementById("mode-raw"),
    btnDefaults: document.getElementById("btn-defaults"),
    btnReload: document.getElementById("btn-reload"),
    btnSave: document.getElementById("btn-save"),
    btnAuth: document.getElementById("btn-auth"),
    btnTheme: document.getElementById("btn-theme"),
    mobileNavBtn: document.getElementById("mobile-nav-btn"),
    sidebar: document.getElementById("sidebar"),
    mainPane: document.getElementById("main-pane"),
    sectionCount: document.getElementById("section-count"),
    sectionNav: document.getElementById("section-nav"),
    bannerStack: document.getElementById("banner-stack"),
    overviewView: document.getElementById("overview-view"),
    chatsView: document.getElementById("chats-view"),
    evalReplayView: document.getElementById("page-eval-replay"),
    personasView: document.getElementById("personas-view"),
    modelPresetsView: document.getElementById("model-presets-view"),
    stickersView: document.getElementById("stickers-view"),
    diariesView: document.getElementById("diaries-view"),
    memoriesView: document.getElementById("memories-view"),
    logsView: document.getElementById("logs-view"),
    usageView: document.getElementById("page-usage"),
    modelCallsView: document.getElementById("page-model-calls"),
    characterKbView: document.getElementById("page-character-kb"),
    kbView: document.getElementById("page-kb"),
    settingsView: document.getElementById("settings-view"),
    visualView: document.getElementById("visual-view"),
    rawView: document.getElementById("raw-view"),
    overviewDryRunToggle: document.getElementById("overview-dry-run-toggle"),
    chatDryRunToggle: document.getElementById("chat-dry-run-toggle"),
    chatModelPresetSelect: document.getElementById("chat-model-preset-select"),
    chatGroupDryRunToggle: document.getElementById("chat-group-dry-run-toggle"),
    chatPrivateDryRunHint: document.getElementById("chat-private-dry-run-hint"),
    btnOverviewRefresh: document.getElementById("btn-overview-refresh"),
    overviewKpiGrid: document.getElementById("overview-kpi-grid"),
    overviewMutedGroups: document.getElementById("overview-muted-groups"),
    overviewNapcatCard: document.getElementById("overview-napcat-card"),
    overviewLatestDiary: document.getElementById("overview-latest-diary"),
    overviewFeatures: document.getElementById("overview-features"),
    usageTimezonePill: document.getElementById("usage-timezone-pill"),
    btnUsageRefresh: document.getElementById("btn-usage-refresh"),
    usageWindowTabs: document.getElementById("usage-window-tabs"),
    usageKindTabs: document.getElementById("usage-kind-tabs"),
    usagePersonaSelect: document.getElementById("usage-persona-select"),
    usageSessionSelect: document.getElementById("usage-session-select"),
    usageAgentTabs: document.getElementById("usage-agent-tabs"),
    usageSubviewTabs: document.getElementById("usage-subview-tabs"),
    usageSubviewOverview: document.getElementById("usage-subview-overview"),
    usageSubviewSessions: document.getElementById("usage-subview-sessions"),
    usageSubviewModels: document.getElementById("usage-subview-models"),
    usageAgentDistPanel: document.getElementById("usage-agent-dist-panel"),
    usageAgentDistHint: document.getElementById("usage-agent-dist-hint"),
    usageAgentDistBar: document.getElementById("usage-agent-dist-bar"),
    usageAgentDistLegend: document.getElementById("usage-agent-dist-legend"),
    usageKpiGrid: document.getElementById("usage-kpi-grid"),
    usageChartMetricPill: document.getElementById("usage-chart-metric-pill"),
    usageChartModeTabs: document.getElementById("usage-chart-mode-tabs"),
    usageChartLegend: document.getElementById("usage-chart-legend"),
    usageTrendChart: document.getElementById("usage-trend-chart"),
    usageFunnelPanel: document.getElementById("usage-funnel-panel"),
    usageFunnelBadges: document.getElementById("usage-funnel-badges"),
    usageFunnelBody: document.getElementById("usage-funnel-body"),
    usageSessionPanel: document.getElementById("usage-session-panel"),
    usageSessionCount: document.getElementById("usage-session-count"),
    usageSessionTable: document.getElementById("usage-session-table"),
    usageHeatmapPanel: document.getElementById("usage-heatmap-panel"),
    usageHeatmapPeak: document.getElementById("usage-heatmap-peak"),
    usageHeatmapGrid: document.getElementById("usage-heatmap-grid"),
    usagePersonaCount: document.getElementById("usage-persona-count"),
    usagePersonaTable: document.getElementById("usage-persona-table"),
    usageAgentCount: document.getElementById("usage-agent-count"),
    usageAgentTable: document.getElementById("usage-agent-table"),
    usageModelCount: document.getElementById("usage-model-count"),
    usageModelTable: document.getElementById("usage-model-table"),
    usageLatencyPanel: document.getElementById("usage-latency-panel"),
    usageLatencyMeta: document.getElementById("usage-latency-meta"),
    usageLatencySummary: document.getElementById("usage-latency-summary"),
    usageLatencyBody: document.getElementById("usage-latency-body"),
    usageSceneCount: document.getElementById("usage-scene-count"),
    usageSceneTable: document.getElementById("usage-scene-table"),
    btnChatsRefresh: document.getElementById("btn-chats-refresh"),
    chatTypeAll: document.getElementById("chat-type-all"),
    chatTypeGroup: document.getElementById("chat-type-group"),
    chatTypePrivate: document.getElementById("chat-type-private"),
    chatSessionSearch: document.getElementById("chat-session-search"),
    chatSessionList: document.getElementById("chat-session-list"),
    chatMobileSessionSelect: document.getElementById("chat-mobile-session-select"),
    chatActiveAvatar: document.getElementById("chat-active-avatar"),
    chatActiveTitle: document.getElementById("chat-active-title"),
    chatActiveBadges: document.getElementById("chat-active-badges"),
    chatActiveKey: document.getElementById("chat-active-key"),
    btnChatProfile: document.getElementById("btn-chat-profile"),
    chatAutoRefreshToggle: document.getElementById("chat-auto-refresh-toggle"),
    chatReplayBanner: document.getElementById("chat-replay-banner"),
    chatReplayBannerMeta: document.getElementById("chat-replay-banner-meta"),
    chatMuteBanner: document.getElementById("chat-mute-banner"),
    btnChatReplayExit: document.getElementById("btn-chat-replay-exit"),
    evalRunsCountBadge: document.getElementById("eval-runs-count-badge"),
    evalDatasetsBar: document.getElementById("eval-datasets-bar"),
    evalComparePanel: document.getElementById("eval-compare-panel"),
    evalCompareTableHost: document.getElementById("eval-compare-table-host"),
    evalRunsList: document.getElementById("eval-runs-list"),
    btnEvalCompare: document.getElementById("btn-eval-compare"),
    btnEvalCompareClose: document.getElementById("btn-eval-compare-close"),
    btnEvalRefresh: document.getElementById("btn-eval-refresh"),
    btnChatMsgsRefresh: document.getElementById("btn-chat-msgs-refresh"),
    chatSubviewTabs: document.getElementById("chat-subview-tabs"),
    chatStreamFilters: document.getElementById("chat-stream-filters"),
    chatMsgSearch: document.getElementById("chat-msg-search"),
    chatCallFilterChips: document.getElementById("chat-call-filter-chips"),
    chatFilterBotOnly: document.getElementById("chat-filter-bot-only"),
    chatStreamStatus: document.getElementById("chat-stream-status"),
    chatTopicBar: document.getElementById("chat-topic-bar"),
    chatStreamScroll: document.getElementById("chat-stream-scroll"),
    chatBgCallsPane: document.getElementById("chat-bg-calls-pane"),
    chatBgCallsSummary: document.getElementById("chat-bg-calls-summary"),
    btnChatBgRefresh: document.getElementById("btn-chat-bg-refresh"),
    chatBgCallsList: document.getElementById("chat-bg-calls-list"),
    chatNewMsgPill: document.getElementById("chat-new-msg-pill"),
    btnChatLoadMore: document.getElementById("btn-chat-load-more"),
    chatMessagesStream: document.getElementById("chat-messages-stream"),
    chatWorkspace: document.querySelector(".chat-workspace"),
    chatResizerLeft: document.getElementById("chat-resizer-left"),
    chatResizerRight: document.getElementById("chat-resizer-right"),
    chatTraceDrawer: document.getElementById("chat-trace-drawer"),
    chatDrawerTitle: document.getElementById("chat-drawer-title"),
    btnChatCopyTraceId: document.getElementById("btn-chat-copy-trace-id"),
    btnChatTraceExpand: document.getElementById("btn-chat-trace-expand"),
    btnChatCopyLlmMsgs: document.getElementById("btn-chat-copy-llm-msgs"),
    btnChatDrawerClose: document.getElementById("btn-chat-drawer-close"),
    chatDrawerMeta: document.getElementById("chat-drawer-meta"),
    chatDrawerTabs: document.getElementById("chat-drawer-tabs"),
    chatDrawerTabCalls: document.getElementById("chat-drawer-tab-calls"),
    chatDrawerTabPipeline: document.getElementById("chat-drawer-tab-pipeline"),
    chatDrawerBody: document.getElementById("chat-drawer-body"),
    mcModal: document.getElementById("mc-modal"),
    mcModalTitle: document.getElementById("mc-modal-title"),
    mcModalMeta: document.getElementById("mc-modal-meta"),
    mcModalClose: document.getElementById("mc-modal-close"),
    mcModalList: document.getElementById("mc-modal-list"),
    mcModalDetail: document.getElementById("mc-modal-detail"),
    mcCountPill: document.getElementById("mc-count-pill"),
    btnMcRefresh: document.getElementById("btn-mc-refresh"),
    mcScopeTabs: document.getElementById("mc-scope-tabs"),
    mcSceneFilter: document.getElementById("mc-scene-filter"),
    mcSessionFilter: document.getElementById("mc-session-filter"),
    mcTableWrap: document.getElementById("mc-table-wrap"),
    btnMcLoadMore: document.getElementById("btn-mc-load-more"),
    chatMediaLightbox: document.getElementById("chat-media-lightbox"),
    chatLightboxBackdrop: document.getElementById("chat-lightbox-backdrop"),
    chatLightboxClose: document.getElementById("chat-lightbox-close"),
    chatLightboxImg: document.getElementById("chat-lightbox-img"),
    chatLightboxMeta: document.getElementById("chat-lightbox-meta"),
    memoryCountBadge: document.getElementById("memory-count-badge"),
    btnMemoriesRefresh: document.getElementById("btn-memories-refresh"),
    memoriesTabItems: document.getElementById("memories-tab-items"),
    memoriesTabGroups: document.getElementById("memories-tab-groups"),
    memoriesTabJargon: document.getElementById("memories-tab-jargon"),
    memoriesTabUsers: document.getElementById("memories-tab-users"),
    memoryGroupPills: document.getElementById("memory-group-pills"),
    memoryGroupFilter: document.getElementById("memory-group-filter"),
    memoryUserFilter: document.getElementById("memory-user-filter"),
    memoryStatusFilter: document.getElementById("memory-status-filter"),
    memoryKindFilter: document.getElementById("memory-kind-filter"),
    memoryQueryFilter: document.getElementById("memory-query-filter"),
    memoriesList: document.getElementById("memories-list"),
    logsTabRuntime: document.getElementById("logs-tab-runtime"),
    logsTabTraces: document.getElementById("logs-tab-traces"),
    logsAutoRefresh: document.getElementById("logs-auto-refresh"),
    btnLogsRefresh: document.getElementById("btn-logs-refresh"),
    logsRuntimePane: document.getElementById("logs-runtime-pane"),
    logsTracesPane: document.getElementById("logs-traces-pane"),
    logsLevelFilter: document.getElementById("logs-level-filter"),
    logsLoggerFilter: document.getElementById("logs-logger-filter"),
    logsQueryFilter: document.getElementById("logs-query-filter"),
    logsSourcePill: document.getElementById("logs-source-pill"),
    btnLogsClear: document.getElementById("btn-logs-clear"),
    logsConsole: document.getElementById("logs-console"),
    tracesStatsBar: document.getElementById("traces-stats-bar"),
    tracesSessionFilter: document.getElementById("traces-session-filter"),
    tracesReasonFilter: document.getElementById("traces-reason-filter"),
    tracesQueryFilter: document.getElementById("traces-query-filter"),
    tracesOnlyReplied: document.getElementById("traces-only-replied"),
    tracesOnlyErrors: document.getElementById("traces-only-errors"),
    tracesList: document.getElementById("traces-list"),
    diaryGenDate: document.getElementById("diary-gen-date"),
    btnDiaryGenerate: document.getElementById("btn-diary-generate"),
    btnDiaryRefresh: document.getElementById("btn-diary-refresh"),
    diaryList: document.getElementById("diary-list"),
    diaryDetail: document.getElementById("diary-detail"),
    sectionHeader: document.getElementById("section-header"),
    formRoot: document.getElementById("form-root"),
    rawEditor: document.getElementById("raw-editor"),
    rawError: document.getElementById("raw-error"),
    btnRawFormat: document.getElementById("btn-raw-format"),
    btnRawValidate: document.getElementById("btn-raw-validate"),
    btnPersonaNew: document.getElementById("btn-persona-new"),
    btnPersonaImport: document.getElementById("btn-persona-import"),
    personaImportFile: document.getElementById("persona-import-file"),
    speakerSyspromptCard: document.getElementById("speaker-sysprompt-card"),
    speakerSyspromptBadge: document.getElementById("speaker-sysprompt-badge"),
    speakerSyspromptCount: document.getElementById("speaker-sysprompt-count"),
    speakerSyspromptEditor: document.getElementById("speaker-sysprompt-editor"),
    speakerSyspromptPath: document.getElementById("speaker-sysprompt-path"),
    btnSpeakerSyspromptReset: document.getElementById("btn-speaker-sysprompt-reset"),
    btnSpeakerSyspromptSave: document.getElementById("btn-speaker-sysprompt-save"),
    personaGrid: document.getElementById("persona-grid"),
    bindingForm: document.getElementById("binding-form"),
    bindingScope: document.getElementById("binding-scope"),
    bindingTargetId: document.getElementById("binding-target-id"),
    bindingPersonaId: document.getElementById("binding-persona-id"),
    btnBindPersona: document.getElementById("btn-bind-persona"),
    bindingListWrap: document.getElementById("binding-list-wrap"),
    personaModal: document.getElementById("persona-modal"),
    personaModalTitle: document.getElementById("persona-modal-title"),
    personaForm: document.getElementById("persona-form"),
    personaFieldId: document.getElementById("persona-field-id"),
    personaFieldPrompt: document.getElementById("persona-field-prompt"),
    personaPromptCount: document.getElementById("persona-prompt-count"),
    personaFieldDirectorCard: document.getElementById("persona-field-director-card"),
    personaFieldErrorMsg: document.getElementById("persona-field-error-msg"),
    btnAddDialogPair: document.getElementById("btn-add-dialog-pair"),
    personaDialogsList: document.getElementById("persona-dialogs-list"),
    personaModalError: document.getElementById("persona-modal-error"),
    personaModalCancel: document.getElementById("persona-modal-cancel"),
    personaModalSave: document.getElementById("persona-modal-save"),
    stickerCountBadge: document.getElementById("sticker-count-badge"),
    stickerDailyQuotaBadge: document.getElementById("sticker-daily-quota-badge"),
    stickerCategoryFilter: document.getElementById("sticker-category-filter"),
    stickerSourceFilter: document.getElementById("sticker-source-filter"),
    stickerSearchInput: document.getElementById("sticker-search-input"),
    stickerIncludeDisabled: document.getElementById("sticker-include-disabled"),
    btnStickerBatchMode: document.getElementById("btn-sticker-batch-mode"),
    btnStickerImportToggle: document.getElementById("btn-sticker-import-toggle"),
    btnStickerCopilotToggle: document.getElementById("btn-sticker-copilot-toggle"),
    stickerBatchBar: document.getElementById("sticker-batch-bar"),
    stickerBatchCount: document.getElementById("sticker-batch-count"),
    btnStickerSelectAll: document.getElementById("btn-sticker-select-all"),
    btnStickerSelectAllFiltered: document.getElementById("btn-sticker-select-all-filtered"),
    btnStickerDeselectAll: document.getElementById("btn-sticker-deselect-all"),
    btnStickerBatchCopilot: document.getElementById("btn-sticker-batch-copilot"),
    btnStickerBatchPin: document.getElementById("btn-sticker-batch-pin"),
    btnStickerBatchUnpin: document.getElementById("btn-sticker-batch-unpin"),
    btnStickerBatchEnable: document.getElementById("btn-sticker-batch-enable"),
    btnStickerBatchDisable: document.getElementById("btn-sticker-batch-disable"),
    btnStickerBatchDelete: document.getElementById("btn-sticker-batch-delete"),
    btnStickerBatchCancel: document.getElementById("btn-sticker-batch-cancel"),
    stickerImportDrawer: document.getElementById("sticker-import-drawer"),
    stickerPackDir: document.getElementById("sticker-pack-dir"),
    btnStickerImport: document.getElementById("btn-sticker-import"),
    btnStickerSyncQq: document.getElementById("btn-sticker-sync-qq"),
    stickerImportProgress: document.getElementById("sticker-import-progress"),
    stickerImportText: document.getElementById("sticker-import-text"),
    stickerImportPct: document.getElementById("sticker-import-pct"),
    stickerImportBar: document.getElementById("sticker-import-bar"),
    stickerGrid: document.getElementById("sticker-grid"),
    stickerLoadMoreWrap: document.getElementById("sticker-load-more-wrap"),
    btnStickerLoadMore: document.getElementById("btn-sticker-load-more"),
    btnStickerTabLibrary: document.getElementById("btn-sticker-tab-library"),
    btnStickerTabHot: document.getElementById("btn-sticker-tab-hot"),
    stickerLibraryPanel: document.getElementById("sticker-library-panel"),
    stickerHotPanel: document.getElementById("sticker-hot-panel"),
    stickerHotGroupFilter: document.getElementById("sticker-hot-group-filter"),
    stickerHotStatusPills: document.getElementById("sticker-hot-status-pills"),
    stickerHotSortSelect: document.getElementById("sticker-hot-sort-select"),
    btnStickerHotRefresh: document.getElementById("btn-sticker-hot-refresh"),
    stickerHotBanner: document.getElementById("sticker-hot-banner"),
    stickerHotGrid: document.getElementById("sticker-hot-grid"),
    stickerHotLoadMoreWrap: document.getElementById("sticker-hot-load-more-wrap"),
    btnStickerHotLoadMore: document.getElementById("btn-sticker-hot-load-more"),
    stickerModal: document.getElementById("sticker-modal"),
    stickerModalPreview: document.getElementById("sticker-modal-preview"),
    stickerModalQuoteBtn: document.getElementById("sticker-modal-quote-btn"),
    stickerModalTitle: document.getElementById("sticker-modal-title"),
    stickerForm: document.getElementById("sticker-form"),
    stickerFieldDesc: document.getElementById("sticker-field-desc"),
    stickerFieldCategory: document.getElementById("sticker-field-category"),
    stickerFieldOcr: document.getElementById("sticker-field-ocr"),
    stickerFieldTags: document.getElementById("sticker-field-tags"),
    stickerFieldScenarios: document.getElementById("sticker-field-scenarios"),
    stickerFieldEnabled: document.getElementById("sticker-field-enabled"),
    stickerModalError: document.getElementById("sticker-modal-error"),
    stickerModalCancel: document.getElementById("sticker-modal-cancel"),
    stickerModalSave: document.getElementById("sticker-modal-save"),
    authModal: document.getElementById("auth-modal"),
    authForm: document.getElementById("auth-form"),
    authInput: document.getElementById("auth-token-input"),
    authToggle: document.getElementById("auth-token-toggle"),
    authError: document.getElementById("auth-error"),
    authClearBtn: document.getElementById("auth-clear-btn"),
    promptModal: document.getElementById("prompt-modal"),
    promptModalTitle: document.getElementById("prompt-modal-title"),
    promptModalKey: document.getElementById("prompt-modal-key"),
    promptModalDesc: document.getElementById("prompt-modal-desc"),
    promptModalTextarea: document.getElementById("prompt-modal-textarea"),
    promptModalCount: document.getElementById("prompt-modal-count"),
    promptModalReset: document.getElementById("prompt-modal-reset"),
    promptModalCancel: document.getElementById("prompt-modal-cancel"),
    promptModalConfirm: document.getElementById("prompt-modal-confirm"),
    btnCharKbInvestigate: document.getElementById("btn-charkb-investigate"),
    btnCharKbRefresh: document.getElementById("btn-charkb-refresh"),
    btnCharKbCreate: document.getElementById("btn-charkb-create"),
    charKbKpiGrid: document.getElementById("charkb-kpi-grid"),
    charKbPipelineBadges: document.getElementById("charkb-pipeline-badges"),
    charKbSearch: document.getElementById("charkb-search"),
    charKbStatusTabs: document.getElementById("charkb-status-tabs"),
    charKbSourceTabs: document.getElementById("charkb-source-tabs"),
    charKbResultCount: document.getElementById("charkb-result-count"),
    charKbGrid: document.getElementById("charkb-grid"),
    charKbModal: document.getElementById("charkb-modal"),
    charKbModalAvatar: document.getElementById("charkb-modal-avatar"),
    charKbModalTitle: document.getElementById("charkb-modal-title"),
    charKbForm: document.getElementById("charkb-form"),
    charKbFieldName: document.getElementById("charkb-field-name"),
    charKbFieldWork: document.getElementById("charkb-field-work"),
    charKbFieldId: document.getElementById("charkb-field-id"),
    charKbFieldWdTag: document.getElementById("charkb-field-wd-tag"),
    charKbFieldStatus: document.getElementById("charkb-field-status"),
    charKbFieldSource: document.getElementById("charkb-field-source"),
    charKbFieldAliases: document.getElementById("charkb-field-aliases"),
    charKbFieldCoreTags: document.getElementById("charkb-field-core-tags"),
    charKbFieldSha256: document.getElementById("charkb-field-sha256"),
    charKbFieldHair: document.getElementById("charkb-field-hair"),
    charKbFieldEyes: document.getElementById("charkb-field-eyes"),
    charKbFieldEars: document.getElementById("charkb-field-ears"),
    charKbFieldHeadwear: document.getElementById("charkb-field-headwear"),
    charKbFieldOutfit: document.getElementById("charkb-field-outfit"),
    charKbFieldDistinguishing: document.getElementById("charkb-field-distinguishing"),
    charKbFieldMustMatch: document.getElementById("charkb-field-must-match"),
    charKbFieldAntiConfusion: document.getElementById("charkb-field-anti-confusion"),
    charKbFieldLore: document.getElementById("charkb-field-lore"),
    charKbModalError: document.getElementById("charkb-modal-error"),
    charKbModalCancel: document.getElementById("charkb-modal-cancel"),
    charKbModalSave: document.getElementById("charkb-modal-save"),
    charKbInvModal: document.getElementById("charkb-investigate-modal"),
    charKbInvAvatar: document.getElementById("charkb-inv-avatar"),
    charKbInvSha256: document.getElementById("charkb-inv-sha256"),
    charKbInvWorks: document.getElementById("charkb-inv-works"),
    charKbInvHint: document.getElementById("charkb-inv-hint"),
    charKbInvError: document.getElementById("charkb-inv-error"),
    charKbInvBtnPreview: document.getElementById("charkb-inv-btn-preview"),
    charKbInvBtnDetective: document.getElementById("charkb-inv-btn-detective"),
    charKbInvResult: document.getElementById("charkb-inv-result"),
    charKbInvClose: document.getElementById("charkb-inv-close"),
    chatMemberPopover: document.getElementById("chat-member-popover"),
    toastContainer: document.getElementById("toast-container"),
  };
}

function clearLocalWidgetState() {
  state.widgetParseErrors.clear();
  state.widgetRawDrafts.clear();
}

function clearErrorsForPrefix(prefixPath) {
  const dot = `${prefixPath}.`;
  for (const key of Array.from(state.errorsByPath.keys())) {
    if (key === prefixPath || key.startsWith(dot)) {
      state.errorsByPath.delete(key);
    }
  }
}

function clearWidgetStateForPrefix(prefixPath) {
  const dot = `${prefixPath}.`;
  for (const key of Array.from(state.widgetParseErrors.keys())) {
    if (key === prefixPath || key.startsWith(dot)) {
      state.widgetParseErrors.delete(key);
    }
  }
  for (const key of Array.from(state.widgetRawDrafts.keys())) {
    if (key === prefixPath || key.startsWith(dot)) {
      state.widgetRawDrafts.delete(key);
    }
  }
}

/* ---------- Theme ---------- */

function initTheme() {
  const stored = localStorage.getItem(THEME_STORAGE_KEY);
  const preferred =
    stored ||
    (window.matchMedia &&
    window.matchMedia("(prefers-color-scheme: light)").matches
      ? "light"
      : "dark");
  applyTheme(preferred);
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem(THEME_STORAGE_KEY, theme);
  els.btnTheme.textContent = theme === "dark" ? "\u2600" : "\u263D";
  els.btnTheme.title =
    theme === "dark" ? "切换为浅色主题" : "切换为深色主题";
}

/* ---------- Auth Token (sessionStorage only) ---------- */

function getAuthToken() {
  return sessionStorage.getItem(TOKEN_STORAGE_KEY) || "";
}

function setAuthToken(token) {
  const next = token || "";
  const prev = getAuthToken();
  if (next) {
    sessionStorage.setItem(TOKEN_STORAGE_KEY, next);
  } else {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  }
  if (next !== prev) {
    clearAvatarCache();
    clearMediaCache();
    clearStickerImageCache();
    clearPageSwrCaches();
    revokeNapcatQrBlob();
    closeChatMediaLightbox();
  }
}

function clearPageSwrCaches() {
  state.diaryDetailCache.clear();
  state.diariesLoaded = false;
  state.stickersLoaded = false;
  state.memoriesLoaded = false;
  state.usageLoaded = false;
  state.overviewLoaded = false;
}

function stopAllPolling() {
  stopLogsPolling();
  stopNapcatPolling();
  stopStickerPolling();
  stopChatPolling();
}

function openAuthModal(errorMessage = "") {
  closeChatMemberPopover();
  els.authInput.value = getAuthToken();
  els.authInput.type = "password";
  els.authToggle.textContent = "显示";
  els.authToggle.setAttribute("aria-label", "显示令牌");
  els.authClearBtn.classList.toggle("hidden", !getAuthToken());
  if (errorMessage) {
    els.authError.textContent = errorMessage;
    els.authError.classList.remove("hidden");
  } else {
    els.authError.textContent = "";
    els.authError.classList.add("hidden");
  }
  els.authModal.classList.remove("hidden");
  els.authInput.focus();
}

function closeAuthModal() {
  els.authModal.classList.add("hidden");
}

function isAuthModalOpen() {
  return Boolean(els.authModal && !els.authModal.classList.contains("hidden"));
}

/* ---------- API Client ---------- */

async function apiFetch(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const token = getAuthToken();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (options.body !== undefined && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(path, {
    ...options,
    headers,
    cache: options.cache ?? "no-store",
  });
  let data = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    data = await response.json();
  }
  return { ok: response.ok, status: response.status, data };
}

/* ---------- Toast ---------- */

function showToast(message, variant = "info", durationMs = 4200) {
  const toast = document.createElement("div");
  toast.className = `toast toast-${variant}`;
  toast.textContent = message;
  els.toastContainer.appendChild(toast);
  window.setTimeout(() => {
    toast.remove();
  }, durationMs);
}

/* ---------- Secret & Constraint Helpers ---------- */

function isSecretField(fieldKey, fieldSchema = null) {
  if (fieldSchema && fieldSchema.x_secret === true) {
    return true;
  }
  return SECRET_SCALAR_RE.test(fieldKey);
}

function isSecretListField(fieldKey) {
  return SECRET_LIST_RE.test(fieldKey);
}

function buildConstraintHint(schema) {
  const parts = [];
  if (schema.minimum !== undefined && schema.maximum !== undefined) {
    parts.push(`${schema.minimum} ~ ${schema.maximum}`);
  } else if (schema.minimum !== undefined) {
    parts.push(`>= ${schema.minimum}`);
  } else if (schema.exclusiveMinimum !== undefined) {
    parts.push(`> ${schema.exclusiveMinimum}`);
  }
  if (schema.maximum !== undefined && schema.minimum === undefined) {
    parts.push(`<= ${schema.maximum}`);
  } else if (schema.exclusiveMaximum !== undefined) {
    parts.push(`< ${schema.exclusiveMaximum}`);
  }
  if (schema.format === "path") {
    parts.push("路径");
  }
  return parts.join("，");
}

/* ---------- Validation Error Mapping ---------- */

function setValidationErrors(errors) {
  state.rawErrors = Array.isArray(errors) ? errors : [];
  state.errorsByPath.clear();
  for (const err of state.rawErrors) {
    const loc = Array.isArray(err.loc) ? err.loc : [];
    const key = pathKey(loc);
    const list = state.errorsByPath.get(key) || [];
    list.push(localizeValidationError(err));
    state.errorsByPath.set(key, list);
  }
}

function formatRawErrorsSummary(errors) {
  return (Array.isArray(errors) ? errors : [])
    .map((e) => `${(e.loc || []).join(".") || "根配置"}：${localizeValidationError(e)}`)
    .join("\n");
}

function countSectionErrors(sectionKey) {
  let count = 0;
  for (const [key, messages] of state.errorsByPath.entries()) {
    if (key === sectionKey || key.startsWith(`${sectionKey}.`)) {
      count += messages.length;
    }
  }
  for (const key of state.widgetParseErrors.keys()) {
    if (key === sectionKey || key.startsWith(`${sectionKey}.`)) {
      count += 1;
    }
  }
  return count;
}

function focusFirstWidgetError() {
  if (state.widgetParseErrors.size === 0) {
    return null;
  }
  const [firstPath, firstMsg] = state.widgetParseErrors.entries().next().value;
  const topSection = firstPath.split(".")[0];
  if (topSection && state.schema?.properties?.[topSection]) {
    state.activeSection = topSection;
    if (state.searchQuery) {
      state.searchQuery = "";
      els.searchInput.value = "";
      els.searchClear.classList.add("hidden");
    }
    renderSidebar();
    renderForm();
  }
  return { path: firstPath, message: firstMsg };
}

/* ---------- Dirty Tracking ---------- */

function recomputeDirty() {
  if (state.corruptedRecovery || state.widgetParseErrors.size > 0) {
    state.dirty = true;
  } else if (state.savedConfig && state.draftConfig) {
    state.dirty =
      JSON.stringify(state.savedConfig) !== JSON.stringify(state.draftConfig);
  } else {
    state.dirty = false;
  }
  if (els.dirtyIndicator) {
    els.dirtyIndicator.classList.toggle("hidden", !state.dirty);
  }
  if (els.navDirtyDot) {
    els.navDirtyDot.classList.toggle("hidden", !state.dirty);
  }
}

/* ---------- Banners ---------- */

function renderBanners() {
  els.bannerStack.textContent = "";

  if (state.corruptedRecovery) {
    const banner = document.createElement("div");
    banner.className = "banner banner-danger";

    const msgWrap = document.createElement("div");
    const strong = document.createElement("strong");
    strong.textContent = "配置恢复模式：";
    msgWrap.appendChild(strong);
    msgWrap.appendChild(
      document.createTextNode(
        state.corruptedRecovery.detail ||
          "现有配置文件无效，请在「原始 JSON」视图中修复或恢复默认配置。"
      )
    );

    const actions = document.createElement("div");
    actions.className = "banner-actions";
    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "btn btn-secondary btn-sm";
    resetBtn.textContent = "恢复默认";
    resetBtn.addEventListener("click", () => {
      void handleLoadDefaults();
    });
    actions.appendChild(resetBtn);

    banner.append(msgWrap, actions);
    els.bannerStack.appendChild(banner);
  } else if (!state.configExists) {
    const banner = document.createElement("div");
    banner.className = "banner banner-info";
    const text = document.createElement("div");
    text.textContent = `配置文件 ${state.meta?.config_path || "config.json"} 尚不存在，当前显示默认配置，点击「保存」即可创建。`;
    banner.appendChild(text);
    els.bannerStack.appendChild(banner);
  }

  if (state.restartRequired) {
    const banner = document.createElement("div");
    banner.className = "banner banner-success";
    const text = document.createElement("div");
    const strong = document.createElement("strong");
    strong.textContent = "配置已保存。";
    text.appendChild(strong);
    text.appendChild(
      document.createTextNode(
        `配置已保存到 ${state.meta?.config_path || "config.json"}，重启 Spectra-bot 后生效。`
      )
    );

    const dismiss = document.createElement("button");
    dismiss.type = "button";
    dismiss.className = "btn btn-secondary btn-sm";
    dismiss.textContent = "知道了";
    dismiss.addEventListener("click", () => {
      state.restartRequired = false;
      renderBanners();
    });

    banner.append(text, dismiss);
    els.bannerStack.appendChild(banner);
  }

  const rootErrors = collectRootAndUnknownErrors(state.errorsByPath, state.schema);
  if (rootErrors.length > 0 && !state.corruptedRecovery) {
    const banner = document.createElement("div");
    banner.className = "banner banner-danger";
    const text = document.createElement("div");
    text.textContent = `配置校验错误：${rootErrors.join(" · ")}`;
    banner.appendChild(text);
    els.bannerStack.appendChild(banner);
  }
}

/* ---------- Search Matching ---------- */

function fieldHeaderMatchesSearch(fieldKey, fieldSchema, sectionTitle, query) {
  if (!query) return true;
  const q = query.toLowerCase();
  const haystacks = [
    fieldKey,
    fieldSchema.title || "",
    fieldSchema.description || "",
    sectionTitle || "",
  ];
  if (Array.isArray(fieldSchema.enum)) {
    for (const optionVal of fieldSchema.enum) {
      haystacks.push(String(optionVal), formatEnumLabel(optionVal));
    }
  } else if (fieldSchema.const !== undefined) {
    haystacks.push(String(fieldSchema.const), formatEnumLabel(fieldSchema.const));
  }
  return haystacks.some((s) => s.toLowerCase().includes(q));
}

export function fieldMatchesSearch(
  fieldKey,
  fieldSchema,
  sectionTitle,
  query,
  rootSchema = state.schema
) {
  if (!query) return true;
  if (fieldHeaderMatchesSearch(fieldKey, fieldSchema, sectionTitle, query)) {
    return true;
  }
  if (fieldSchema.properties && typeof fieldSchema.properties === "object") {
    for (const [childKey, rawChild] of Object.entries(fieldSchema.properties)) {
      const { schema: childSchema } = unwrapSchema(rawChild, rootSchema);
      if (fieldMatchesSearch(childKey, childSchema, sectionTitle, query, rootSchema)) {
        return true;
      }
    }
  }
  return false;
}

function countSectionMatches(sectionKey, query) {
  const rawProp = state.schema?.properties?.[sectionKey];
  if (!rawProp) return 0;
  const { schema: sectionSchema } = unwrapSchema(rawProp, state.schema);
  const props = sectionSchema.properties || {};
  const sectionTitle = sectionSchema.title || sectionKey;
  let count = 0;
  for (const [k, rawChild] of Object.entries(props)) {
    const { schema: childSchema } = unwrapSchema(rawChild, state.schema);
    if (fieldMatchesSearch(k, childSchema, sectionTitle, query)) {
      count += 1;
    }
  }
  return count;
}

/* ---------- Sidebar ---------- */

function renderSidebar() {
  els.sectionNav.textContent = "";
  const properties = state.schema?.properties || {};
  const sectionKeys = Object.keys(properties);
  els.sectionCount.textContent = String(sectionKeys.length);

  const groups = groupSchemaSections(state.schema);
  for (const group of groups) {
    const visibleKeys = [];
    for (const key of group.keys) {
      const matchCount = countSectionMatches(key, state.searchQuery);
      if (state.searchQuery && matchCount === 0) continue;
      visibleKeys.push({ key, matchCount });
    }
    if (visibleKeys.length === 0) continue;

    const groupEl = document.createElement("div");
    groupEl.className = "subnav-group";

    const labelEl = document.createElement("div");
    labelEl.className = "subnav-group-label";
    labelEl.textContent = group.label;
    groupEl.appendChild(labelEl);

    for (const { key, matchCount } of visibleKeys) {
      const { schema: sectionSchema } = unwrapSchema(properties[key], state.schema);
      const title = sectionSchema.title || key;
      const errorCount = countSectionErrors(key);
      const customizedCount =
        state.draftConfig && state.defaultsConfig
          ? countCustomizedFields(
              sectionSchema,
              state.draftConfig,
              state.defaultsConfig,
              state.schema,
              [key]
            )
          : 0;

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "nav-item";
      if (!state.searchQuery && state.activeSection === key) {
        btn.classList.add("active");
      }
      btn.title = sectionSchema.description
        ? `${title} (${key}) — ${sectionSchema.description}`
        : `${title} (${key})`;

      const titleEl = document.createElement("span");
      titleEl.className = "nav-item-title";
      titleEl.textContent = title;

      const badges = document.createElement("div");
      badges.className = "nav-badges";

      if (errorCount > 0) {
        const errBadge = document.createElement("span");
        errBadge.className = "badge-error";
        errBadge.textContent = String(errorCount);
        errBadge.title = `${errorCount} 处校验错误`;
        badges.appendChild(errBadge);
      }

      if (state.searchQuery) {
        const countBadge = document.createElement("span");
        countBadge.className = "badge-count";
        countBadge.textContent = String(matchCount);
        badges.appendChild(countBadge);
      } else {
        const customDot = document.createElement("span");
        customDot.className = "customized-dot";
        customDot.setAttribute("data-section-customized", key);
        customDot.title = "包含已自定义配置项";
        customDot.classList.toggle("hidden", customizedCount === 0);
        badges.appendChild(customDot);
      }

      btn.append(titleEl, badges);
      btn.addEventListener("click", () => {
        state.activeSection = key;
        if (state.searchQuery) {
          state.searchQuery = "";
          els.searchInput.value = "";
          els.searchClear.classList.add("hidden");
        }
        if (state.settingsSubMode !== "visual") {
          switchSettingsSubMode("visual");
        }
        renderSidebar();
        renderForm();
      });

      groupEl.appendChild(btn);
    }

    els.sectionNav.appendChild(groupEl);
  }
}

/* ---------- Prompt Expand Modal ---------- */

function updatePromptModalCount() {
  if (!els.promptModalCount || !els.promptModalTextarea) return;
  els.promptModalCount.textContent = `${els.promptModalTextarea.value.length} 字符`;
}

function openPromptModal({ path, fieldKey, schema, nullable, textareaEl }) {
  if (!els.promptModal) return;
  const fullPathKey = pathKey(path);
  const defaultVal = getValueAtPath(state.defaultsConfig, path);
  const currentVal = textareaEl
    ? textareaEl.value
    : (() => {
        const eff = getEffectiveValue(
          state.draftConfig,
          state.defaultsConfig,
          path,
          schema
        );
        return eff == null ? "" : String(eff);
      })();

  state.promptModal = {
    path: [...path],
    fullPathKey,
    nullable,
    defaultVal,
    textareaEl,
  };

  els.promptModalTitle.textContent = schema.title || fieldKey;
  els.promptModalKey.textContent = fullPathKey;
  if (schema.description) {
    els.promptModalDesc.textContent = schema.description;
    els.promptModalDesc.classList.remove("hidden");
  } else {
    els.promptModalDesc.textContent = "";
    els.promptModalDesc.classList.add("hidden");
  }
  els.promptModalTextarea.value = currentVal;
  els.promptModalReset.classList.toggle("hidden", defaultVal === undefined);
  updatePromptModalCount();
  els.promptModal.classList.remove("hidden");
  els.promptModalTextarea.focus();
}

function closePromptModal() {
  if (!els.promptModal) return;
  els.promptModal.classList.add("hidden");
  state.promptModal = null;
}

function confirmPromptModal() {
  if (!state.promptModal) return;
  const { path, fullPathKey, nullable, textareaEl } = state.promptModal;
  const rawValue = els.promptModalTextarea.value;
  const serialized = serializeStringInput(rawValue, nullable);
  clearWidgetStateForPrefix(fullPathKey);
  if (textareaEl && textareaEl.isConnected) {
    textareaEl.value = rawValue;
  }
  onFieldMutated(path, serialized);
  closePromptModal();
}

/* ---------- Live Field Indicators ---------- */

function syncFieldResetButton(path) {
  if (!els.formRoot) return;
  const fullPathKey = pathKey(path);
  const escaped =
    typeof CSS !== "undefined" && typeof CSS.escape === "function"
      ? CSS.escape(fullPathKey)
      : fullPathKey.replace(/["\\]/g, "\\$&");
  const btn = els.formRoot.querySelector(`[data-reset-path="${escaped}"]`);
  if (!btn) return;
  const defaultVal = getValueAtPath(state.defaultsConfig, path);
  if (defaultVal === undefined) {
    btn.classList.add("hidden");
    return;
  }
  const currentVal = getValueAtPath(state.draftConfig, path);
  const isModified =
    !valuesEqual(currentVal, defaultVal) ||
    state.widgetParseErrors.has(fullPathKey);
  btn.classList.toggle("hidden", !isModified);
}

function syncCustomizedBadges() {
  if (!els.formRoot || !state.schema || !state.defaultsConfig) return;
  const badges = els.formRoot.querySelectorAll("[data-customized-badge]");
  for (const badge of badges) {
    const collapsePath = badge.getAttribute("data-customized-badge");
    if (!collapsePath) continue;
    let count = 0;
    if (collapsePath.endsWith(".__advanced__")) {
      const secKey = collapsePath.slice(0, -".__advanced__".length);
      const rawSec = state.schema.properties?.[secKey];
      if (rawSec) {
        const { schema: secSchema } = unwrapSchema(rawSec, state.schema);
        const { collapsedLeafEntries } = partitionSectionFields(
          secSchema.properties || {},
          state.schema
        );
        count = countCustomizedEntries(
          collapsedLeafEntries,
          state.draftConfig,
          state.defaultsConfig,
          state.schema,
          [secKey]
        );
      }
    } else {
      const segs = collapsePath.split(".");
      let curSchema = state.schema;
      let valid = true;
      for (const seg of segs) {
        const rawProp = curSchema?.properties?.[seg];
        if (!rawProp) {
          valid = false;
          break;
        }
        curSchema = unwrapSchema(rawProp, state.schema).schema;
      }
      if (valid && curSchema?.properties) {
        count = countCustomizedFields(
          curSchema,
          state.draftConfig,
          state.defaultsConfig,
          state.schema,
          segs
        );
      }
    }
    if (count > 0) {
      badge.textContent = `已修改 ${count} 项`;
      badge.classList.remove("hidden");
    } else {
      badge.textContent = "";
      badge.classList.add("hidden");
    }
  }
  if (els.sectionNav && state.draftConfig) {
    const dots = els.sectionNav.querySelectorAll("[data-section-customized]");
    for (const dot of dots) {
      const secKey = dot.getAttribute("data-section-customized");
      const rawSec = secKey ? state.schema.properties?.[secKey] : null;
      if (!rawSec) continue;
      const { schema: secSchema } = unwrapSchema(rawSec, state.schema);
      const count = countCustomizedFields(
        secSchema,
        state.draftConfig,
        state.defaultsConfig,
        state.schema,
        [secKey]
      );
      dot.classList.toggle("hidden", count === 0);
    }
  }
}

/* ---------- Field Widgets ---------- */

function onFieldMutated(path, value) {
  setValueAtPath(state.draftConfig, path, value);
  const fullPath = pathKey(path);
  clearErrorsForPrefix(fullPath);
  // Clear section-level error (e.g. SessionConfig._validate_window_bounds) when any child changes
  if (path.length >= 2) {
    state.errorsByPath.delete(pathKey(path.slice(0, -1)));
  }
  recomputeDirty();
  renderSidebar();
  syncFieldResetButton(path);
  syncCustomizedBadges();
}

function createErrorList(messages) {
  const div = document.createElement("div");
  div.className = "inline-error";
  div.setAttribute("role", "alert");
  div.textContent = messages.join(" • ");
  return div;
}

function renderListWidget(path, fieldKey, value, itemType) {
  const fullPath = pathKey(path);
  const isNumeric = itemType === "integer" || itemType === "number";
  const maskItems = !isNumeric && isSecretListField(fieldKey);

  const preservedDraft = state.widgetRawDrafts.get(fullPath);
  const rawItems = Array.isArray(preservedDraft)
    ? [...preservedDraft]
    : (Array.isArray(value) ? value : []).map((v) => (v == null ? "" : String(v)));

  const wrap = document.createElement("div");
  wrap.className = "list-widget";

  const parseErr = document.createElement("div");
  parseErr.className = "inline-error hidden";
  parseErr.setAttribute("role", "alert");

  function syncList() {
    if (!isNumeric) {
      state.widgetParseErrors.delete(fullPath);
      state.widgetRawDrafts.delete(fullPath);
      parseErr.classList.add("hidden");
      onFieldMutated(path, [...rawItems]);
      return;
    }

    const parsedValues = [];
    for (let i = 0; i < rawItems.length; i += 1) {
      const res = parseListItemValue(rawItems[i], itemType);
      if (!res.ok) {
        const msg = `第 ${i + 1} 项：${res.error}`;
        state.widgetParseErrors.set(fullPath, msg);
        state.widgetRawDrafts.set(fullPath, [...rawItems]);
        parseErr.textContent = msg;
        parseErr.classList.remove("hidden");
        recomputeDirty();
        renderSidebar();
        return;
      }
      parsedValues.push(res.value);
    }

    state.widgetParseErrors.delete(fullPath);
    state.widgetRawDrafts.delete(fullPath);
    parseErr.classList.add("hidden");
    onFieldMutated(path, parsedValues);
  }

  function rerender() {
    wrap.textContent = "";
    if (rawItems.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-hint";
      empty.textContent = "暂无条目";
      wrap.appendChild(empty);
    }

    rawItems.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "list-item";

      const input = document.createElement("input");
      input.className = "text-input";
      input.type = maskItems ? "password" : isNumeric ? "number" : "text";
      if (isNumeric) {
        input.step = itemType === "integer" ? "1" : "any";
      }
      input.value = item;
      input.addEventListener("input", () => {
        if (isNumeric && input.validity?.badInput) {
          const msg = `第 ${idx + 1} 项：请输入有效的数字。`;
          state.widgetParseErrors.set(fullPath, msg);
          state.widgetRawDrafts.set(fullPath, [...rawItems]);
          parseErr.textContent = msg;
          parseErr.classList.remove("hidden");
          recomputeDirty();
          renderSidebar();
          return;
        }
        rawItems[idx] = input.value;
        syncList();
      });
      row.appendChild(input);

      if (maskItems) {
        const toggle = document.createElement("button");
        toggle.type = "button";
        toggle.className = "icon-btn-inline";
        toggle.textContent = "显示";
        toggle.addEventListener("click", () => {
          const showing = input.type === "text";
          input.type = showing ? "password" : "text";
          toggle.textContent = showing ? "显示" : "隐藏";
        });
        row.appendChild(toggle);
      }

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "btn btn-danger-ghost";
      removeBtn.textContent = "删除";
      removeBtn.addEventListener("click", () => {
        rawItems.splice(idx, 1);
        syncList();
        rerender();
      });
      row.appendChild(removeBtn);

      wrap.appendChild(row);
    });

    const addRow = document.createElement("div");
    addRow.className = "list-add-row";

    const addInput = document.createElement("input");
    addInput.className = "text-input";
    addInput.type = maskItems ? "password" : isNumeric ? "number" : "text";
    if (isNumeric) {
      addInput.step = itemType === "integer" ? "1" : "any";
    }
    addInput.placeholder = maskItems
      ? "输入密钥..."
      : isNumeric
        ? itemType === "integer"
          ? "输入整数..."
          : "输入数字..."
        : "输入新项...";

    const addBtn = document.createElement("button");
    addBtn.type = "button";
    addBtn.className = "btn btn-secondary btn-sm";
    addBtn.textContent = "+ 添加";

    const commitAdd = () => {
      if (isNumeric) {
        if (addInput.validity?.badInput) {
          parseErr.textContent = "请先输入有效的数字再添加。";
          parseErr.classList.remove("hidden");
          return;
        }
        const res = parseListItemValue(addInput.value, itemType);
        if (!res.ok) {
          parseErr.textContent = res.error;
          parseErr.classList.remove("hidden");
          return;
        }
        rawItems.push(String(res.value));
      } else {
        const trimmed = addInput.value.trim();
        if (!trimmed) return;
        rawItems.push(trimmed);
      }
      addInput.value = "";
      syncList();
      rerender();
    };

    addBtn.addEventListener("click", commitAdd);
    addInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        commitAdd();
      }
    });

    addRow.append(addInput, addBtn);
    wrap.appendChild(addRow);

    const existingErr = state.widgetParseErrors.get(fullPath);
    if (existingErr) {
      parseErr.textContent = existingErr;
      parseErr.classList.remove("hidden");
    } else {
      parseErr.classList.add("hidden");
    }
    wrap.appendChild(parseErr);
  }

  rerender();
  return wrap;
}

function renderKeyValueWidget(path, value) {
  const fullPath = pathKey(path);
  const preserved = state.widgetRawDrafts.get(fullPath);
  const entries = Array.isArray(preserved)
    ? preserved.map((e) => ({ key: e.key, value: e.value }))
    : Object.entries(
        value && typeof value === "object" && !Array.isArray(value) ? value : {}
      ).map(([k, v]) => ({ key: k, value: v == null ? "" : String(v) }));

  const wrap = document.createElement("div");
  wrap.className = "list-widget";

  const parseErr = document.createElement("div");
  parseErr.className = "inline-error hidden";
  parseErr.setAttribute("role", "alert");

  function syncObject() {
    const validated = validateKeyValueEntries(entries);
    if (!validated.ok) {
      state.widgetParseErrors.set(fullPath, validated.error);
      state.widgetRawDrafts.set(
        fullPath,
        entries.map((e) => ({ key: e.key, value: e.value }))
      );
      parseErr.textContent = validated.error;
      parseErr.classList.remove("hidden");
      recomputeDirty();
      renderSidebar();
      return;
    }
    state.widgetParseErrors.delete(fullPath);
    state.widgetRawDrafts.delete(fullPath);
    parseErr.classList.add("hidden");
    onFieldMutated(path, validated.value);
  }

  function rerender() {
    wrap.textContent = "";
    if (entries.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-hint";
      empty.textContent = "暂无条目";
      wrap.appendChild(empty);
    }

    entries.forEach((entry, idx) => {
      const row = document.createElement("div");
      row.className = "kv-row";

      const keyInput = document.createElement("input");
      keyInput.className = "text-input mono";
      keyInput.type = "text";
      keyInput.placeholder = "键名";
      keyInput.value = entry.key;

      const valWrap = document.createElement("div");
      valWrap.className = "secret-input-wrap";

      const valInput = document.createElement("input");
      valInput.className = "text-input";
      const looksSecret = SECRET_HEADER_KEY_RE.test(entry.key);
      valInput.type = looksSecret ? "password" : "text";
      valInput.placeholder = "键值";
      valInput.value = entry.value;

      valWrap.appendChild(valInput);

      if (looksSecret) {
        const toggleBtn = document.createElement("button");
        toggleBtn.type = "button";
        toggleBtn.className = "icon-btn-inline";
        toggleBtn.textContent = "显示";
        toggleBtn.addEventListener("click", () => {
          const showing = valInput.type === "text";
          valInput.type = showing ? "password" : "text";
          toggleBtn.textContent = showing ? "显示" : "隐藏";
        });
        valWrap.appendChild(toggleBtn);
      }

      keyInput.addEventListener("input", () => {
        entry.key = keyInput.value;
        syncObject();
      });
      valInput.addEventListener("input", () => {
        entry.value = valInput.value;
        syncObject();
      });

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "btn btn-danger-ghost";
      removeBtn.textContent = "删除";
      removeBtn.addEventListener("click", () => {
        entries.splice(idx, 1);
        syncObject();
        rerender();
      });

      row.append(keyInput, valWrap, removeBtn);
      wrap.appendChild(row);
    });

    const addBtn = document.createElement("button");
    addBtn.type = "button";
    addBtn.className = "btn btn-secondary btn-sm";
    addBtn.style.alignSelf = "flex-start";
    addBtn.textContent = "+ 添加键值";
    addBtn.addEventListener("click", () => {
      entries.push({ key: "", value: "" });
      rerender();
    });
    wrap.appendChild(addBtn);

    const existingErr = state.widgetParseErrors.get(fullPath);
    if (existingErr) {
      parseErr.textContent = existingErr;
      parseErr.classList.remove("hidden");
    } else {
      parseErr.classList.add("hidden");
    }
    wrap.appendChild(parseErr);
  }

  rerender();
  return wrap;
}

function renderJsonObjectWidget(path, value) {
  const fieldKey = pathKey(path);
  const wrap = document.createElement("div");
  wrap.className = "list-widget";

  const textarea = document.createElement("textarea");
  textarea.className = "textarea-input mono";
  textarea.spellcheck = false;

  const preservedText = state.widgetRawDrafts.get(fieldKey);
  textarea.value =
    typeof preservedText === "string"
      ? preservedText
      : JSON.stringify(value && typeof value === "object" ? value : {}, null, 2);

  const parseErr = document.createElement("div");
  parseErr.className = "inline-error hidden";
  parseErr.setAttribute("role", "alert");

  const existingErr = state.widgetParseErrors.get(fieldKey);
  if (existingErr) {
    parseErr.textContent = existingErr;
    parseErr.classList.remove("hidden");
    textarea.classList.add("input-error");
  }

  textarea.addEventListener("input", () => {
    const raw = textarea.value.trim();
    if (!raw) {
      state.widgetParseErrors.delete(fieldKey);
      state.widgetRawDrafts.delete(fieldKey);
      parseErr.classList.add("hidden");
      textarea.classList.remove("input-error");
      onFieldMutated(path, {});
      return;
    }
    try {
      const parsed = JSON.parse(raw);
      if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("必须是 JSON 对象（{ ... }）。");
      }
      state.widgetParseErrors.delete(fieldKey);
      state.widgetRawDrafts.delete(fieldKey);
      parseErr.classList.add("hidden");
      textarea.classList.remove("input-error");
      onFieldMutated(path, parsed);
    } catch (err) {
      const msg =
        err instanceof Error && CJK_RE.test(err.message)
          ? err.message
          : `JSON 格式无效：${err instanceof Error ? err.message : "无法解析"}`;
      state.widgetParseErrors.set(fieldKey, msg);
      state.widgetRawDrafts.set(fieldKey, textarea.value);
      parseErr.textContent = msg;
      parseErr.classList.remove("hidden");
      textarea.classList.add("input-error");
      recomputeDirty();
      renderSidebar();
    }
  });

  wrap.append(textarea, parseErr);
  return wrap;
}

function createCollapsibleContainer({
  collapseKey,
  titleText,
  keyBadgeText,
  descriptionText,
  customizedCount,
  hasError,
  forceOpen,
  onTogglePersist,
}) {
  const details = document.createElement("details");
  details.className = "nested-card nested-collapsible";
  details.dataset.collapsePath = collapseKey;
  if (hasError) {
    details.classList.add("has-error");
  }
  details.open = Boolean(forceOpen || state.expandedPaths.has(collapseKey));

  const summary = document.createElement("summary");
  summary.className = "nested-summary";

  const left = document.createElement("div");
  left.className = "nested-summary-left";

  const chevron = document.createElement("span");
  chevron.className = "collapse-chevron";
  chevron.setAttribute("aria-hidden", "true");
  chevron.textContent = "\u25B6";

  const title = document.createElement("span");
  title.className = "field-label";
  title.textContent = titleText;

  left.append(chevron, title);

  if (keyBadgeText) {
    const keyBadge = document.createElement("span");
    keyBadge.className = "field-key";
    keyBadge.textContent = keyBadgeText;
    left.appendChild(keyBadge);
  }

  const right = document.createElement("div");
  right.className = "nested-summary-right";

  const customizedBadge = document.createElement("span");
  customizedBadge.className = "badge-customized";
  customizedBadge.setAttribute("data-customized-badge", collapseKey);
  if (customizedCount > 0) {
    customizedBadge.textContent = `已修改 ${customizedCount} 项`;
  } else {
    customizedBadge.classList.add("hidden");
  }
  right.appendChild(customizedBadge);

  summary.append(left, right);
  details.appendChild(summary);

  const body = document.createElement("div");
  body.className = "nested-collapsible-body";
  if (descriptionText) {
    const desc = document.createElement("p");
    desc.className = "field-desc";
    desc.textContent = descriptionText;
    body.appendChild(desc);
  }
  details.appendChild(body);

  details.addEventListener("toggle", () => {
    if (onTogglePersist) {
      onTogglePersist(details.open);
    } else if (!forceOpen) {
      if (details.open) {
        state.expandedPaths.add(collapseKey);
      } else {
        state.expandedPaths.delete(collapseKey);
      }
    }
  });

  return { details, body };
}

function renderField(path, fieldKey, rawFieldSchema, sectionTitle = "") {
  const { schema, nullable } = unwrapSchema(rawFieldSchema, state.schema);
  const fullPathKey = pathKey(path);
  const currentValue = getEffectiveValue(
    state.draftConfig,
    state.defaultsConfig,
    path,
    schema
  );

  // Nested sub-model object with declared properties
  if (schema.type === "object" && schema.properties) {
    const nestedErrors = collectLeafFieldErrors(
      fullPathKey,
      state.errorsByPath,
      state.widgetParseErrors,
      false
    );
    const unmatchedNested = collectUnmatchedSectionErrors(
      fullPathKey,
      schema,
      state.schema,
      state.errorsByPath
    );
    const headerErrors = Array.from(new Set([...nestedErrors, ...unmatchedNested]));
    const hasDescendantErrors = hasErrorsUnderPath(
      fullPathKey,
      state.errorsByPath,
      state.widgetParseErrors
    );

    let childEntries = Object.entries(schema.properties);
    if (
      state.searchQuery &&
      !fieldHeaderMatchesSearch(fieldKey, schema, sectionTitle, state.searchQuery)
    ) {
      childEntries = childEntries.filter(([ck, rawChild]) => {
        const { schema: childSchema } = unwrapSchema(rawChild, state.schema);
        return fieldMatchesSearch(ck, childSchema, sectionTitle, state.searchQuery);
      });
    }

    if (schema.x_collapsed === true) {
      const customizedCount = countCustomizedFields(
        schema,
        state.draftConfig,
        state.defaultsConfig,
        state.schema,
        path
      );
      const forceOpen = Boolean(state.searchQuery) || hasDescendantErrors;
      const { details, body } = createCollapsibleContainer({
        collapseKey: fullPathKey,
        titleText: schema.title || fieldKey,
        keyBadgeText: fullPathKey,
        descriptionText: schema.description || "",
        customizedCount,
        hasError: headerErrors.length > 0 || hasDescendantErrors,
        forceOpen,
      });

      if (nullable) {
        const nullRow = document.createElement("label");
        nullRow.className = "nullable-row";
        const nullCheckbox = document.createElement("input");
        nullCheckbox.type = "checkbox";
        nullCheckbox.checked = currentValue === null || currentValue === undefined;
        nullCheckbox.addEventListener("change", () => {
          clearWidgetStateForPrefix(fullPathKey);
          if (nullCheckbox.checked) {
            onFieldMutated(path, null);
          } else {
            onFieldMutated(path, defaultValueForNonScalarNullable(schema, state.schema));
          }
          renderForm();
        });
        nullRow.append(nullCheckbox, document.createTextNode("设为未设置 (null)"));
        body.appendChild(nullRow);
      }

      if (headerErrors.length > 0) {
        body.appendChild(createErrorList(headerErrors));
      }

      if (!nullable || (currentValue !== null && currentValue !== undefined)) {
        const children = document.createElement("div");
        children.className = "nested-children";
        for (const [childKey, childSchema] of childEntries) {
          children.appendChild(
            renderField([...path, childKey], childKey, childSchema, sectionTitle)
          );
        }
        body.appendChild(children);
      }
      return details;
    }

    const card = document.createElement("div");
    card.className = "nested-card";
    if (headerErrors.length > 0) {
      card.classList.add("has-error");
    }

    const header = document.createElement("div");
    header.className = "nested-header";

    const titleRow = document.createElement("div");
    titleRow.className = "field-title-row";
    const title = document.createElement("span");
    title.className = "field-label";
    title.textContent = schema.title || fieldKey;
    const keyBadge = document.createElement("span");
    keyBadge.className = "field-key";
    keyBadge.textContent = fullPathKey;
    titleRow.append(title, keyBadge);
    header.appendChild(titleRow);

    if (schema.description) {
      const desc = document.createElement("p");
      desc.className = "field-desc";
      desc.textContent = schema.description;
      header.appendChild(desc);
    }

    if (nullable) {
      const nullRow = document.createElement("label");
      nullRow.className = "nullable-row";
      const nullCheckbox = document.createElement("input");
      nullCheckbox.type = "checkbox";
      nullCheckbox.checked = currentValue === null || currentValue === undefined;
      nullCheckbox.addEventListener("change", () => {
        clearWidgetStateForPrefix(fullPathKey);
        if (nullCheckbox.checked) {
          onFieldMutated(path, null);
        } else {
          onFieldMutated(path, defaultValueForNonScalarNullable(schema, state.schema));
        }
        renderForm();
      });
      nullRow.append(nullCheckbox, document.createTextNode("设为未设置 (null)"));
      header.appendChild(nullRow);
    }

    if (headerErrors.length > 0) {
      header.appendChild(createErrorList(headerErrors));
    }
    card.appendChild(header);

    if (!nullable || (currentValue !== null && currentValue !== undefined)) {
      const children = document.createElement("div");
      children.className = "nested-children";
      for (const [childKey, childSchema] of childEntries) {
        children.appendChild(
          renderField([...path, childKey], childKey, childSchema, sectionTitle)
        );
      }
      card.appendChild(children);
    }
    return card;
  }

  const serverFieldErrors = collectLeafFieldErrors(
    fullPathKey,
    state.errorsByPath,
    new Map(),
    true
  );
  const hasAnyError =
    serverFieldErrors.length > 0 || state.widgetParseErrors.has(fullPathKey);

  const card = document.createElement("div");
  card.className = "field-card";
  card.dataset.path = fullPathKey;
  if (hasAnyError) {
    card.classList.add("has-error");
  }

  const info = document.createElement("div");
  info.className = "field-info";

  const titleRow = document.createElement("div");
  titleRow.className = "field-title-row";

  const label = document.createElement("label");
  label.className = "field-label";
  label.textContent = schema.title || fieldKey;
  const inputId = `field-${fullPathKey.replace(/[^a-zA-Z0-9_-]/g, "_")}`;
  label.htmlFor = inputId;

  const keyBadge = document.createElement("span");
  keyBadge.className = "field-key";
  keyBadge.textContent = fieldKey;

  titleRow.append(label, keyBadge);

  const hint = buildConstraintHint(schema);
  if (hint) {
    const constraint = document.createElement("span");
    constraint.className = "field-constraint";
    constraint.textContent = hint;
    titleRow.appendChild(constraint);
  }

  const fieldActions = document.createElement("div");
  fieldActions.className = "field-actions";

  const defaultVal = getValueAtPath(state.defaultsConfig, path);
  if (defaultVal !== undefined) {
    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "btn-field-action btn-reset-field";
    resetBtn.setAttribute("data-reset-path", fullPathKey);
    resetBtn.textContent = "\u21BA 恢复默认";
    resetBtn.title = "恢复该项默认值";
    const isModified =
      !valuesEqual(currentValue, defaultVal) ||
      state.widgetParseErrors.has(fullPathKey);
    if (!isModified) {
      resetBtn.classList.add("hidden");
    }
    resetBtn.addEventListener("click", () => {
      const restored = deepClone(defaultVal);
      clearWidgetStateForPrefix(fullPathKey);
      onFieldMutated(path, restored);
      renderForm();
    });
    fieldActions.appendChild(resetBtn);
  }

  titleRow.appendChild(fieldActions);
  info.appendChild(titleRow);

  if (schema.description) {
    const desc = document.createElement("p");
    desc.className = "field-desc";
    desc.textContent = schema.description;
    info.appendChild(desc);
  }

  // Non-nullable boolean -> accessible pill switch on the right
  if (schema.type === "boolean" && !nullable) {
    const row = document.createElement("div");
    row.className = "field-card-row";

    const controlWrap = document.createElement("div");
    controlWrap.className = "field-control-inline";

    const switchLabel = document.createElement("label");
    switchLabel.className = "switch-toggle";

    const checkbox = document.createElement("input");
    checkbox.id = inputId;
    checkbox.type = "checkbox";
    checkbox.className = "switch-input";
    checkbox.setAttribute("role", "switch");
    checkbox.checked = Boolean(currentValue);

    const slider = document.createElement("span");
    slider.className = "switch-slider";

    const switchText = document.createElement("span");
    switchText.className = "switch-text";
    switchText.textContent = checkbox.checked ? "已启用" : "已关闭";

    checkbox.addEventListener("change", () => {
      switchText.textContent = checkbox.checked ? "已启用" : "已关闭";
      onFieldMutated(path, checkbox.checked);
    });

    switchLabel.append(checkbox, slider, switchText);
    controlWrap.appendChild(switchLabel);
    row.append(info, controlWrap);
    card.appendChild(row);
    if (serverFieldErrors.length > 0) {
      card.appendChild(createErrorList(serverFieldErrors));
    }
    return card;
  }

  card.appendChild(info);

  const control = document.createElement("div");
  control.className = "field-control";

  // Nullable non-scalar (array / additionalProperties object) -> safe unset toggle
  const isNonScalar = schema.type === "array" || schema.type === "object";
  if (nullable && isNonScalar) {
    const nullRow = document.createElement("label");
    nullRow.className = "nullable-row";
    const nullCheckbox = document.createElement("input");
    nullCheckbox.type = "checkbox";
    nullCheckbox.checked = currentValue === null || currentValue === undefined;
    nullCheckbox.addEventListener("change", () => {
      clearWidgetStateForPrefix(fullPathKey);
      if (nullCheckbox.checked) {
        onFieldMutated(path, null);
      } else {
        onFieldMutated(path, defaultValueForNonScalarNullable(schema, state.schema));
      }
      renderForm();
    });
    nullRow.append(nullCheckbox, document.createTextNode("设为未设置 (null)"));
    control.appendChild(nullRow);

    if (currentValue === null || currentValue === undefined) {
      card.appendChild(control);
      if (serverFieldErrors.length > 0) {
        card.appendChild(createErrorList(serverFieldErrors));
      }
      return card;
    }
  }

  // Nullable boolean -> select with 未设置 (null) / 启用 / 关闭
  if (schema.type === "boolean" && nullable) {
    const select = document.createElement("select");
    select.id = inputId;
    select.className = "select-input";
    if (hasAnyError) select.classList.add("input-error");

    const options = [
      { value: "", label: "— 未设置 (null) —" },
      { value: "true", label: "启用 (true)" },
      { value: "false", label: "关闭 (false)" },
    ];
    for (const item of options) {
      const opt = document.createElement("option");
      opt.value = item.value;
      opt.textContent = item.label;
      if (
        (item.value === "" && (currentValue === null || currentValue === undefined)) ||
        (item.value === "true" && currentValue === true) ||
        (item.value === "false" && currentValue === false)
      ) {
        opt.selected = true;
      }
      select.appendChild(opt);
    }
    select.addEventListener("change", () => {
      onFieldMutated(path, serializeNullableBoolSelect(select.value));
    });
    control.appendChild(select);
  }
  // Const (single literal)
  else if (schema.const !== undefined && !nullable) {
    const input = document.createElement("input");
    input.id = inputId;
    input.className = "text-input";
    input.type = "text";
    input.value = formatEnumLabel(schema.const);
    input.readOnly = true;
    input.disabled = true;
    control.appendChild(input);
  }
  // Enum (or nullable const) -> select
  else if (Array.isArray(schema.enum) || (schema.const !== undefined && nullable)) {
    const enumValues = Array.isArray(schema.enum) ? schema.enum : [schema.const];
    const select = document.createElement("select");
    select.id = inputId;
    select.className = "select-input";
    if (hasAnyError) select.classList.add("input-error");

    if (nullable) {
      const unsetOpt = document.createElement("option");
      unsetOpt.value = "";
      unsetOpt.textContent = "— 未设置 (null) —";
      if (currentValue === null || currentValue === undefined) {
        unsetOpt.selected = true;
      }
      select.appendChild(unsetOpt);
    }

    for (const optionVal of enumValues) {
      const opt = document.createElement("option");
      opt.value = String(optionVal);
      opt.textContent = formatEnumLabel(optionVal);
      if (
        currentValue !== null &&
        currentValue !== undefined &&
        String(currentValue) === String(optionVal)
      ) {
        opt.selected = true;
      }
      select.appendChild(opt);
    }

    select.addEventListener("change", () => {
      if (nullable) {
        onFieldMutated(
          path,
          serializeNullableEnumSelect(select.selectedIndex, enumValues)
        );
      } else {
        const matched = enumValues[select.selectedIndex];
        onFieldMutated(path, matched !== undefined ? matched : select.value);
      }
    });
    control.appendChild(select);
  }
  // Integer / Number
  else if (schema.type === "integer" || schema.type === "number") {
    const input = document.createElement("input");
    input.id = inputId;
    input.className = "text-input";
    if (hasAnyError) input.classList.add("input-error");
    input.type = "number";
    input.step = schema.type === "integer" ? "1" : "any";
    if (schema.minimum !== undefined) input.min = String(schema.minimum);
    if (schema.maximum !== undefined) input.max = String(schema.maximum);
    if (nullable) input.placeholder = "未设置 (null)";

    const preservedText = state.widgetRawDrafts.get(fullPathKey);
    input.value =
      typeof preservedText === "string"
        ? preservedText
        : currentValue == null
          ? ""
          : String(currentValue);

    const parseErr = document.createElement("div");
    parseErr.className = "inline-error hidden";
    parseErr.setAttribute("role", "alert");

    const existingErr = state.widgetParseErrors.get(fullPathKey);
    if (existingErr) {
      parseErr.textContent = existingErr;
      parseErr.classList.remove("hidden");
    }

    input.addEventListener("input", () => {
      const res = parseNumberInput(input.value, schema.type, {
        nullable,
        badInput: Boolean(input.validity?.badInput),
      });
      if (!res.ok) {
        state.widgetParseErrors.set(fullPathKey, res.error);
        state.widgetRawDrafts.set(fullPathKey, input.value);
        parseErr.textContent = res.error;
        parseErr.classList.remove("hidden");
        input.classList.add("input-error");
        card.classList.add("has-error");
        recomputeDirty();
        renderSidebar();
        return;
      }
      state.widgetParseErrors.delete(fullPathKey);
      state.widgetRawDrafts.delete(fullPathKey);
      parseErr.classList.add("hidden");
      input.classList.remove("input-error");
      if (serverFieldErrors.length === 0) {
        card.classList.remove("has-error");
      }
      onFieldMutated(path, res.value);
    });
    control.append(input, parseErr);
  }
  // Array
  else if (schema.type === "array") {
    const { schema: itemSchema } = unwrapSchema(schema.items || {}, state.schema);
    const itemType = itemSchema.type || "string";
    control.appendChild(renderListWidget(path, fieldKey, currentValue, itemType));
  }
  // Object with additionalProperties (dict[str, str] vs dict[str, Any])
  else if (schema.type === "object") {
    const addProps = schema.additionalProperties;
    const isStringMap =
      addProps &&
      typeof addProps === "object" &&
      unwrapSchema(addProps, state.schema).schema.type === "string";
    if (isStringMap) {
      control.appendChild(renderKeyValueWidget(path, currentValue));
    } else {
      control.appendChild(renderJsonObjectWidget(path, currentValue));
    }
  }
  // String (default)
  else {
    const strVal = currentValue == null ? "" : String(currentValue);
    if (isSecretField(fieldKey, schema)) {
      const secretWrap = document.createElement("div");
      secretWrap.className = "secret-input-wrap";

      const input = document.createElement("input");
      input.id = inputId;
      input.className = "text-input";
      if (hasAnyError) input.classList.add("input-error");
      input.type = "password";
      input.autocomplete = "off";
      if (nullable) input.placeholder = "未设置 (null)";
      input.value = strVal;
      input.addEventListener("input", () => {
        onFieldMutated(path, serializeStringInput(input.value, nullable));
      });

      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "icon-btn-inline";
      toggle.textContent = "显示";
      toggle.addEventListener("click", () => {
        const showing = input.type === "text";
        input.type = showing ? "password" : "text";
        toggle.textContent = showing ? "显示" : "隐藏";
      });

      secretWrap.append(input, toggle);
      control.appendChild(secretWrap);
    } else if (isTextareaField(schema, fieldKey, strVal)) {
      const textarea = document.createElement("textarea");
      textarea.id = inputId;
      textarea.className = "textarea-input";
      textarea.rows = getTextareaRows(schema);
      if (hasAnyError) textarea.classList.add("input-error");
      if (nullable) textarea.placeholder = "未设置 (null)";
      textarea.value = strVal;
      textarea.addEventListener("input", () => {
        onFieldMutated(path, serializeStringInput(textarea.value, nullable));
      });
      control.appendChild(textarea);

      const expandBtn = document.createElement("button");
      expandBtn.type = "button";
      expandBtn.className = "btn-field-action";
      expandBtn.textContent = "展开编辑";
      expandBtn.title = "在宽屏弹窗中编辑长文本";
      expandBtn.addEventListener("click", () => {
        openPromptModal({ path, fieldKey, schema, nullable, textareaEl: textarea });
      });
      fieldActions.prepend(expandBtn);
    } else {
      const input = document.createElement("input");
      input.id = inputId;
      input.className = "text-input";
      if (hasAnyError) input.classList.add("input-error");
      input.type = "text";
      if (nullable) input.placeholder = "未设置 (null)";
      input.value = strVal;
      input.addEventListener("input", () => {
        onFieldMutated(path, serializeStringInput(input.value, nullable));
      });
      control.appendChild(input);
    }
  }

  card.appendChild(control);
  if (serverFieldErrors.length > 0) {
    card.appendChild(createErrorList(serverFieldErrors));
  }
  return card;
}

/* ---------- Form Renderer ---------- */

function renderForm() {
  if (!state.schema || !state.draftConfig) {
    return;
  }
  els.sectionHeader.textContent = "";
  els.formRoot.textContent = "";

  const properties = state.schema.properties || {};
  const sectionKeys = Object.keys(properties);

  if (state.searchQuery) {
    const heading = document.createElement("h2");
    heading.className = "section-heading";
    heading.textContent = `搜索结果：「${state.searchQuery}」`;
    els.sectionHeader.appendChild(heading);

    let totalRendered = 0;
    for (const secKey of sectionKeys) {
      const { schema: secSchema } = unwrapSchema(properties[secKey], state.schema);
      const secTitle = secSchema.title || secKey;
      const fields = secSchema.properties || {};
      const matchingEntries = Object.entries(fields).filter(([fk, rawChild]) => {
        const { schema: childSchema } = unwrapSchema(rawChild, state.schema);
        return fieldMatchesSearch(fk, childSchema, secTitle, state.searchQuery);
      });
      if (matchingEntries.length === 0) continue;

      const group = document.createElement("div");
      group.className = "section-group";

      const groupTitle = document.createElement("h3");
      groupTitle.className = "section-group-title";
      groupTitle.textContent = secTitle;
      group.appendChild(groupTitle);

      for (const [fk, rawChild] of matchingEntries) {
        group.appendChild(renderField([secKey, fk], fk, rawChild, secTitle));
        totalRendered += 1;
      }
      els.formRoot.appendChild(group);
    }

    if (totalRendered === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-search";
      empty.textContent = "未找到匹配的配置项。";
      els.formRoot.appendChild(empty);
    }
    return;
  }

  const activeKey = state.activeSection || getDefaultSettingsSection(state.schema);
  if (!activeKey || !properties[activeKey]) {
    return;
  }
  state.activeSection = activeKey;

  const { schema: sectionSchema } = unwrapSchema(properties[activeKey], state.schema);
  const heading = document.createElement("h2");
  heading.className = "section-heading";
  heading.textContent = sectionSchema.title || activeKey;
  els.sectionHeader.appendChild(heading);

  if (sectionSchema.description) {
    const desc = document.createElement("p");
    desc.className = "section-desc";
    desc.textContent = sectionSchema.description;
    els.sectionHeader.appendChild(desc);
  }

  const sectionErrors = collectUnmatchedSectionErrors(
    activeKey,
    sectionSchema,
    state.schema,
    state.errorsByPath
  );
  if (sectionErrors.length > 0) {
    const banner = document.createElement("div");
    banner.className = "banner banner-danger";
    banner.style.marginTop = "10px";
    banner.textContent = sectionErrors.join(" • ");
    els.sectionHeader.appendChild(banner);
  }

  const fields = sectionSchema.properties || {};
  const sectionTitle = sectionSchema.title || activeKey;
  const { regularEntries, collapsedLeafEntries } = partitionSectionFields(
    fields,
    state.schema
  );
  for (const [fieldKey, fieldSchema] of regularEntries) {
    els.formRoot.appendChild(
      renderField([activeKey, fieldKey], fieldKey, fieldSchema, sectionTitle)
    );
  }

  if (collapsedLeafEntries.length > 0) {
    const collapseKey = `${activeKey}.__advanced__`;
    const customizedCount = countCustomizedEntries(
      collapsedLeafEntries,
      state.draftConfig,
      state.defaultsConfig,
      state.schema,
      [activeKey]
    );
    const hasError = collapsedLeafEntries.some(([fk]) =>
      hasErrorsUnderPath(
        `${activeKey}.${fk}`,
        state.errorsByPath,
        state.widgetParseErrors
      )
    );
    const { details, body } = createCollapsibleContainer({
      collapseKey,
      titleText: "高级选项",
      keyBadgeText: `${collapsedLeafEntries.length} 项`,
      descriptionText: "",
      customizedCount,
      hasError,
      forceOpen: hasError,
    });
    const children = document.createElement("div");
    children.className = "nested-children";
    for (const [fieldKey, fieldSchema] of collapsedLeafEntries) {
      children.appendChild(
        renderField([activeKey, fieldKey], fieldKey, fieldSchema, sectionTitle)
      );
    }
    body.appendChild(children);
    els.formRoot.appendChild(details);
  }
}

/* ---------- Raw JSON Mode ---------- */

function setRawError(message) {
  if (message) {
    els.rawError.textContent = message;
    els.rawError.classList.remove("hidden");
  } else {
    els.rawError.textContent = "";
    els.rawError.classList.add("hidden");
  }
}

function parseRawEditorJson() {
  try {
    const parsed = JSON.parse(els.rawEditor.value);
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { ok: false, error: "根配置必须是 JSON 对象（{ ... }）。" };
    }
    return { ok: true, value: parsed };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : "JSON 语法无效。",
    };
  }
}

function closeMobileRail() {
  if (els.appRail) {
    els.appRail.classList.remove("open");
  }
  if (els.appRailBackdrop) {
    els.appRailBackdrop.classList.add("hidden");
  }
}

function applyPageDom() {
  const page = state.activePage;
  const navEntries = [
    ["overview", els.modeOverview, els.overviewView],
    ["chats", els.modeChats, els.chatsView],
    ["eval-replay", els.modeEvalReplay, els.evalReplayView],
    ["personas", els.modePersonas, els.personasView],
    ["model-presets", els.modeModelPresets, els.modelPresetsView],
    ["stickers", els.modeStickers, els.stickersView],
    ["diaries", els.modeDiaries, els.diariesView],
    ["memories", els.modeMemories, els.memoriesView],
    ["character-kb", els.modeCharacterKb, els.characterKbView],
    ["kb", els.modeKb, els.kbView],
    ["logs", els.modeLogs, els.logsView],
    ["usage", els.modeUsage, els.usageView],
    ["model-calls", els.modeModelCalls, els.modelCallsView],
    ["settings", els.modeSettings, els.settingsView],
  ];

  for (const [key, btn, view] of navEntries) {
    const active = page === key;
    if (btn) {
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
    if (view) {
      view.classList.toggle("hidden", !active);
    }
  }
  if (els.mainPane) {
    els.mainPane.classList.toggle("is-chats-page", page === "chats");
  }

  const isVisual = state.settingsSubMode === "visual";
  const isRaw = state.settingsSubMode === "raw";
  if (els.modeVisual) {
    els.modeVisual.classList.toggle("active", isVisual);
    els.modeVisual.setAttribute("aria-selected", String(isVisual));
  }
  if (els.modeRaw) {
    els.modeRaw.classList.toggle("active", isRaw);
    els.modeRaw.setAttribute("aria-selected", String(isRaw));
  }
  if (els.visualView) {
    els.visualView.classList.toggle("hidden", !isVisual);
  }
  if (els.rawView) {
    els.rawView.classList.toggle("hidden", !isRaw);
  }
  if (els.sidebar) {
    els.sidebar.classList.toggle("hidden", !isVisual);
  }
  if (els.dirtyIndicator) {
    els.dirtyIndicator.classList.toggle("hidden", !state.dirty);
  }
  if (els.navDirtyDot) {
    els.navDirtyDot.classList.toggle("hidden", !state.dirty);
  }
  if (page === "settings") {
    syncSettingsTopbarHeight();
  }
}

function switchSettingsSubMode(targetSubMode) {
  if (targetSubMode === state.settingsSubMode) return true;

  if (state.settingsSubMode === "raw" && targetSubMode === "visual") {
    const parsed = parseRawEditorJson();
    if (!parsed.ok) {
      setRawError(`请先修复 JSON 语法错误再切换回表单视图：${parsed.error}`);
      showToast("JSON 格式无效，请先修复语法错误再切换到表单视图。", "danger");
      return false;
    }
    clearLocalWidgetState();
    state.draftConfig = parsed.value;
    setRawError("");
    recomputeDirty();
    renderSidebar();
    renderForm();
  } else if (targetSubMode === "raw") {
    if (state.widgetParseErrors.size > 0) {
      const first = focusFirstWidgetError();
      showToast(
        `请先修正「${first.path}」中的无效输入再切换到原始 JSON：${first.message}`,
        "danger"
      );
      return false;
    }
    if (state.draftConfig && !state.corruptedRecovery) {
      els.rawEditor.value = JSON.stringify(state.draftConfig, null, 2);
      setRawError("");
    }
  }

  state.settingsSubMode = targetSubMode;
  applyPageDom();
  return true;
}

async function loadPageData(
  page,
  {
    afterAuth = false,
    forceConfig = false,
    prefetchedChatsRes = null,
    prefetchedDryRunRes = null,
    prefetchedRes = null,
  } = {}
) {
  if (page === "overview") {
    return loadOverview({ prefetchedRes });
  }
  if (page === "settings") {
    if (forceConfig || !state.schemaConfigLoaded || !state.schema) {
      return ensureSchemaAndConfigLoaded({ force: Boolean(forceConfig) });
    }
    if (state.settingsSubMode === "visual") {
      renderSidebar();
      renderForm();
    } else if (state.draftConfig && !state.corruptedRecovery) {
      els.rawEditor.value = JSON.stringify(state.draftConfig, null, 2);
      setRawError("");
    }
    return true;
  }
  if (page === "chats") {
    reclampChatColumns();
    syncChatReplayBannerDom();
    if (afterAuth) {
      const hadActiveSession = Boolean(state.chatActiveSessionKey);
      const prevSelectedTrace = state.chatSelectedTraceId;
      state.chatTracePayloadCache.clear();
      const [sessionsOk] = await Promise.all([
        loadChatSessions({ keepSelection: true }),
        state.dryRunLoaded ? Promise.resolve(true) : loadDryRunStatus(),
      ]);
      if (sessionsOk && hadActiveSession && state.chatActiveSessionKey) {
        await loadChatMessages({ reset: true });
        if (prevSelectedTrace && state.chatTracesById.has(prevSelectedTrace)) {
          void selectChatTrace(prevSelectedTrace);
        }
      }
      if (sessionsOk && state.activePage === "chats" && !state.chatReplayRunId) {
        closeAuthModal();
        startChatPolling();
      } else {
        stopChatPolling();
      }
      return sessionsOk;
    }
    if (prefetchedDryRunRes) {
      await loadDryRunStatus({ silent: true, prefetchedRes: prefetchedDryRunRes });
    } else if (!state.dryRunLoaded) {
      void loadDryRunStatus();
    }
    if (
      typeof modelPresetsState !== "undefined" &&
      !modelPresetsState.loaded &&
      !state.chatReplayRunId &&
      typeof loadModelPresets === "function"
    ) {
      void loadModelPresets({ silent: true });
    }
    const sessionsOk = await loadChatSessions({
      keepSelection: true,
      prefetchedRes: prefetchedChatsRes,
    });
    if (sessionsOk && state.activePage === "chats" && !state.chatReplayRunId) {
      startChatPolling();
    } else {
      stopChatPolling();
    }
    return sessionsOk;
  }
  if (page === "eval-replay") {
    return loadEvalReplayPage();
  }
  if (page === "personas") {
    return loadPersonas();
  }
  if (page === "model-presets") {
    return loadModelPresets();
  }
  if (page === "stickers") {
    return loadStickers({ prefetchedRes });
  }
  if (page === "diaries") {
    return loadDiaries("", { prefetchedRes });
  }
  if (page === "memories") {
    return loadMemories({ prefetchedRes });
  }
  if (page === "logs") {
    const res = await refreshActiveLogsView();
    if (state.activePage === "logs" && state.logsAutoRefresh) {
      startLogsPolling();
    }
    return res;
  }
  if (page === "usage") {
    return loadUsage({ prefetchedRes });
  }
  if (page === "model-calls") {
    return loadModelCallsPage({ reset: true });
  }
  if (page === "character-kb") {
    return loadCharacterKb();
  }
  if (page === "kb") {
    return loadKbPage();
  }
  return undefined;
}

function handleHashChange() {
  if (typeof window === "undefined" || !window.location) return;
  const rawHash = window.location.hash || "";
  const targetPage = parsePageFromHash(rawHash);
  if (isExplicitInvalidPageHash(rawHash)) {
    syncPageHash(targetPage, { replace: true });
  }
  switchPage(targetPage, { updateHash: false });
}

function switchPage(targetPage, { updateHash = true, replaceHash = false } = {}) {
  closeMobileRail();
  const nextPage = VALID_WEBUI_PAGE_SET.has(targetPage) ? targetPage : "overview";
  if (nextPage === state.activePage) return;

  const prevPage = state.activePage;
  if (prevPage === "overview" && nextPage !== "overview") {
    stopNapcatPolling();
  }
  if (prevPage === "chats" && nextPage !== "chats") {
    stopChatPolling();
    closeChatMemberPopover();
    if (state.chatReplayRunId) {
      state.chatReplayRunId = null;
      state.chatReplayRunMeta = null;
      if (typeof clearPageSwrCaches === "function") {
        clearPageSwrCaches();
      }
      resetChatroomStateForModeSwitch();
      syncChatReplayBannerDom();
    }
  }
  if (prevPage === "stickers" && nextPage !== "stickers") {
    stopStickerPolling();
    if (typeof invalidateStickerLoads === "function") {
      invalidateStickerLoads();
    }
    if (typeof releasePendingStickerImages === "function") {
      releasePendingStickerImages();
    }
  }
  if (prevPage === "logs" && nextPage !== "logs") {
    stopLogsPolling();
  }
  if (prevPage === "settings" && state.settingsSubMode === "raw") {
    const parsed = parseRawEditorJson();
    if (parsed.ok) {
      clearLocalWidgetState();
      state.draftConfig = parsed.value;
      setRawError("");
      recomputeDirty();
    }
  }

  state.activePage = nextPage;
  if (updateHash) {
    syncPageHash(nextPage, { replace: replaceHash });
  }
  applyPageDom();

  if (isAuthModalOpen()) {
    return;
  }

  void loadPageData(nextPage);
}

function focusSettingsField(focusField) {
  if (focusField && typeof document !== "undefined") {
    const inputId = `field-${String(focusField).replace(/[^a-zA-Z0-9_-]/g, "_")}`;
    const inputEl = document.getElementById(inputId);
    const cardEl = els.formRoot
      ? els.formRoot.querySelector(`[data-path="${focusField}"]`)
      : null;
    const scrollTarget = inputEl || cardEl;
    if (scrollTarget && typeof scrollTarget.scrollIntoView === "function") {
      scrollTarget.scrollIntoView({ behavior: "smooth", block: "center" });
    }
    if (inputEl && typeof inputEl.focus === "function") {
      inputEl.focus();
    }
    return;
  }
  if (typeof window !== "undefined") {
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
}

function openSettingsSection(sectionKey, focusField = "") {
  if (sectionKey) {
    state.activeSection = sectionKey;
  }
  if (state.searchQuery) {
    state.searchQuery = "";
    if (els.searchInput) els.searchInput.value = "";
    if (els.searchClear) els.searchClear.classList.add("hidden");
  }
  if (state.settingsSubMode !== "visual") {
    if (!switchSettingsSubMode("visual")) {
      switchPage("settings");
      return;
    }
  }
  const needsLoad = !state.schemaConfigLoaded || !state.schema;
  if (state.activePage !== "settings") {
    switchPage("settings");
  } else if (needsLoad) {
    void ensureSchemaAndConfigLoaded();
  } else {
    renderSidebar();
    renderForm();
  }
  if (needsLoad) {
    void ensureSchemaAndConfigLoaded().then((ok) => {
      if (!ok || state.activePage !== "settings") return;
      if (sectionKey) {
        const props = state.schema?.properties || {};
        if (props[sectionKey]) {
          state.activeSection = sectionKey;
          renderSidebar();
          renderForm();
        }
      }
      focusSettingsField(focusField);
    });
    return;
  }
  focusSettingsField(focusField);
}

/* ---------- Persona Manager ---------- */

function setPersonaModalError(message) {
  if (!els.personaModalError) return;
  if (message) {
    els.personaModalError.textContent = message;
    els.personaModalError.classList.remove("hidden");
  } else {
    els.personaModalError.textContent = "";
    els.personaModalError.classList.add("hidden");
  }
}

function updatePersonaPromptCount() {
  if (!els.personaPromptCount || !els.personaFieldPrompt) return;
  els.personaPromptCount.textContent = `${els.personaFieldPrompt.value.length} 字符`;
}

function renderPersonaDialogPairs() {
  if (!els.personaDialogsList || !state.personaModal) return;
  els.personaDialogsList.textContent = "";
  const pairs = state.personaModal.pairs;

  if (pairs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-hint";
    empty.textContent = "暂未添加预设示范对话，可点击右上角「+ 添加一组示范对话」。";
    els.personaDialogsList.appendChild(empty);
    return;
  }

  pairs.forEach((pair, idx) => {
    const card = document.createElement("div");
    card.className = "dialog-pair-card";

    const head = document.createElement("div");
    head.className = "dialog-pair-head";

    const title = document.createElement("span");
    title.className = "dialog-pair-title";
    title.textContent = `第 ${idx + 1} 组示范对话`;

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn btn-danger-ghost";
    removeBtn.textContent = "删除此组";
    removeBtn.addEventListener("click", () => {
      state.personaModal.pairs.splice(idx, 1);
      setPersonaModalError("");
      renderPersonaDialogPairs();
    });

    head.append(title, removeBtn);

    const grid = document.createElement("div");
    grid.className = "dialog-pair-grid";

    const userCol = document.createElement("div");
    userCol.className = "dialog-pair-col";
    const userLabel = document.createElement("label");
    userLabel.className = "dialog-pair-label";
    userLabel.textContent = "用户示范消息";
    const userArea = document.createElement("textarea");
    userArea.className = "textarea-input";
    userArea.rows = 2;
    userArea.placeholder = "例如：你好呀，今天过得怎么样？";
    userArea.value = pair.user;
    userArea.addEventListener("input", () => {
      pair.user = userArea.value;
      setPersonaModalError("");
    });
    userCol.append(userLabel, userArea);

    const assistantCol = document.createElement("div");
    assistantCol.className = "dialog-pair-col";
    const assistantLabel = document.createElement("label");
    assistantLabel.className = "dialog-pair-label";
    assistantLabel.textContent = "助手示范回复";
    const assistantArea = document.createElement("textarea");
    assistantArea.className = "textarea-input";
    assistantArea.rows = 2;
    assistantArea.placeholder = "例如：还不错呀，刚摸完鱼，你呢？";
    assistantArea.value = pair.assistant;
    assistantArea.addEventListener("input", () => {
      pair.assistant = assistantArea.value;
      setPersonaModalError("");
    });
    assistantCol.append(assistantLabel, assistantArea);

    grid.append(userCol, assistantCol);
    card.append(head, grid);
    els.personaDialogsList.appendChild(card);
  });
}

function openPersonaModal({ mode = "create", persona = null } = {}) {
  if (!els.personaModal) return;
  const isEdit = mode === "edit";
  state.personaModal = {
    mode: isEdit ? "edit" : "create",
    originalId: isEdit && persona ? persona.persona_id : null,
    pairs: groupDialogsIntoPairs(persona?.begin_dialogs || []),
    saving: false,
  };

  els.personaModalTitle.textContent = isEdit
    ? `编辑人格预设：${persona?.persona_id || ""}`
    : "新建人格预设";
  els.personaFieldId.value = persona?.persona_id || "";
  els.personaFieldId.disabled = isEdit;
  els.personaFieldPrompt.value = persona?.system_prompt || "";
  if (els.personaFieldDirectorCard) {
    els.personaFieldDirectorCard.value = persona?.director_persona_card || "";
  }
  els.personaFieldErrorMsg.value = persona?.custom_error_message || "";
  els.personaModalSave.disabled = false;
  els.personaModalSave.textContent = "保存人格";
  setPersonaModalError("");
  updatePersonaPromptCount();
  renderPersonaDialogPairs();

  els.personaModal.classList.remove("hidden");
  if (isEdit) {
    els.personaFieldPrompt.focus();
  } else {
    els.personaFieldId.focus();
  }
}

function closePersonaModal() {
  if (!els.personaModal) return;
  els.personaModal.classList.add("hidden");
  state.personaModal = null;
}

async function handleSavePersona() {
  if (!state.personaModal || state.personaModal.saving) return;
  const isEdit = state.personaModal.mode === "edit";
  const validation = validatePersonaDraft({
    persona_id: isEdit ? state.personaModal.originalId : els.personaFieldId.value,
    system_prompt: els.personaFieldPrompt.value,
    pairs: state.personaModal.pairs,
    custom_error_message: els.personaFieldErrorMsg.value,
    director_persona_card: els.personaFieldDirectorCard?.value || "",
    isEdit,
  });

  if (!validation.ok) {
    setPersonaModalError(validation.error);
    return;
  }

  state.personaModal.saving = true;
  els.personaModalSave.disabled = true;
  els.personaModalSave.textContent = "保存中...";
  setPersonaModalError("");

  try {
    const {
      persona_id,
      system_prompt,
      begin_dialogs,
      custom_error_message,
      director_persona_card,
    } = validation.value;
    const url = isEdit
      ? `/api/personas/${encodeURIComponent(persona_id)}`
      : "/api/personas";
    const method = isEdit ? "PUT" : "POST";
    const body = isEdit
      ? {
          system_prompt,
          begin_dialogs,
          custom_error_message,
          director_persona_card,
        }
      : {
          persona_id,
          system_prompt,
          begin_dialogs,
          custom_error_message,
          director_persona_card,
        };

    const res = await apiFetch(url, {
      method,
      body: JSON.stringify(body),
    });

    if (res.status === 401) {
      openAuthModal("访问令牌无效，请重新输入。");
      return;
    }

    if (!res.ok) {
      setPersonaModalError(res.data?.detail || "保存人格预设失败。");
      return;
    }

    closePersonaModal();
    await loadPersonas();
    showToast(
      isEdit
        ? `已更新人格预设「${persona_id}」，下一轮对话立即生效。`
        : `已创建人格预设「${persona_id}」。`,
      "success"
    );
  } catch (err) {
    setPersonaModalError(
      `保存时发生网络错误：${err instanceof Error ? err.message : String(err)}`
    );
  } finally {
    if (state.personaModal) {
      state.personaModal.saving = false;
    }
    els.personaModalSave.disabled = false;
    els.personaModalSave.textContent = "保存人格";
  }
}

async function handleDeletePersona(personaId) {
  if (personaId === "default") return;
  const bindingCount = state.personaBindings.filter(
    (b) => b.persona_id === personaId
  ).length;
  const confirmMsg =
    bindingCount > 0
      ? `确定要删除人格预设「${personaId}」吗？同时会解除其关联的 ${bindingCount} 个会话绑定，此操作不可撤销。`
      : `确定要删除人格预设「${personaId}」吗？此操作不可撤销。`;
  if (!window.confirm(confirmMsg)) {
    return;
  }

  const res = await apiFetch(`/api/personas/${encodeURIComponent(personaId)}`, {
    method: "DELETE",
  });
  if (res.status === 401) {
    openAuthModal("需要身份验证。");
    return;
  }
  if (!res.ok) {
    showToast(res.data?.detail || "删除人格预设失败。", "danger");
    return;
  }
  await loadPersonas();
  showToast(`已删除人格预设「${personaId}」。`, "success");
}

async function handleSetDefaultPersona(personaId) {
  if (!state.savedConfig && !state.draftConfig && !state.defaultsConfig) {
    const loaded = await ensureSchemaAndConfigLoaded();
    if (!loaded) return;
  }
  if (state.corruptedRecovery) {
    showToast(
      "当前配置文件存在语法或校验错误，请先在「原始 JSON」中修复后再修改默认人格。",
      "warning"
    );
    return;
  }

  const baseSource = state.savedConfig || state.draftConfig || state.defaultsConfig;
  if (!baseSource) {
    showToast("配置尚未加载完成，请稍后重试。", "warning");
    return;
  }

  const payload = deepClone(baseSource);
  if (!payload.session || typeof payload.session !== "object") {
    payload.session = {};
  }
  payload.session.default_persona_id = personaId;

  const res = await apiFetch("/api/config", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
  if (res.status === 401) {
    openAuthModal("访问令牌无效，请重新输入。");
    return;
  }
  if (!res.ok || !res.data?.saved) {
    showToast(res.data?.detail || "设置默认人格失败。", "danger");
    return;
  }

  const wasDirty = state.dirty;
  state.configExists = true;
  state.savedConfig = deepClone(res.data.config);
  if (!wasDirty) {
    state.draftConfig = deepClone(res.data.config);
    els.rawEditor.value = JSON.stringify(state.draftConfig, null, 2);
  } else if (state.draftConfig && typeof state.draftConfig === "object") {
    if (!state.draftConfig.session || typeof state.draftConfig.session !== "object") {
      state.draftConfig.session = {};
    }
    state.draftConfig.session.default_persona_id = personaId;
  }
  state.defaultPersonaId = personaId;
  recomputeDirty();
  renderForm();
  renderPersonasView();
  showToast(`已将「${personaId}」设为全局默认人格并写入配置文件。`, "success");
}

function handleExportPersona(persona) {
  const exported = serializePersonaExport(persona);
  const blob = new Blob([`${JSON.stringify(exported, null, 2)}\n`], {
    type: "application/json;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `${exported.persona_id || "persona"}.persona.json`;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
  showToast(`已导出人格预设「${exported.persona_id}」。`, "info");
}

async function handleImportPersonaFile(file) {
  if (!file) return;
  try {
    const rawText = await file.text();
    const parsed = parsePersonaImportJson(rawText);
    if (!parsed.ok) {
      showToast(parsed.error, "danger", 5200);
      return;
    }
    openPersonaModal({ mode: "create", persona: parsed.value });
    const exists = state.personas.some(
      (p) => p.persona_id === parsed.value.persona_id
    );
    showToast(
      exists
        ? `已载入导入的人格「${parsed.value.persona_id}」，该 ID 已存在，请修改 ID 后点击「保存人格」。`
        : `已载入导入的人格「${parsed.value.persona_id}」，确认无误后点击「保存人格」。`,
      exists ? "warning" : "info",
      5000
    );
  } catch (err) {
    showToast(
      `读取导入文件失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  }
}

async function handleBindPersona() {
  const scope = els.bindingScope.value;
  const targetId = els.bindingTargetId.value.trim();
  const personaId = els.bindingPersonaId.value;

  if (!targetId) {
    showToast("请输入目标群号或 QQ 号。", "warning");
    els.bindingTargetId.focus();
    return;
  }
  if (!personaId) {
    showToast("请先选择要绑定的人格预设。", "warning");
    return;
  }

  els.btnBindPersona.disabled = true;
  try {
    const res = await apiFetch("/api/persona-bindings", {
      method: "PUT",
      body: JSON.stringify({
        scope,
        target_id: targetId,
        persona_id: personaId,
      }),
    });
    if (res.status === 401) {
      openAuthModal("需要身份验证。");
      return;
    }
    if (!res.ok) {
      showToast(res.data?.detail || "绑定会话人格失败。", "danger");
      return;
    }
    els.bindingTargetId.value = "";
    await loadPersonas();
    const scopeLabel = scope === "group" ? "群聊" : "私聊";
    showToast(
      `已将${scopeLabel} ${targetId} 绑定至人格「${personaId}」，下一轮对话生效。`,
      "success"
    );
  } finally {
    els.btnBindPersona.disabled = false;
  }
}

async function handleUnbindPersona(scope, targetId) {
  const res = await apiFetch(
    `/api/persona-bindings/${encodeURIComponent(scope)}/${encodeURIComponent(targetId)}`,
    { method: "DELETE" }
  );
  if (res.status === 401) {
    openAuthModal("需要身份验证。");
    return;
  }
  if (!res.ok) {
    showToast(res.data?.detail || "解除绑定失败。", "danger");
    return;
  }
  await loadPersonas();
  const scopeLabel = scope === "group" ? "群聊" : "私聊";
  showToast(`已解除${scopeLabel} ${targetId} 的专属人格绑定。`, "info");
}

function renderPersonasView() {
  if (!els.personaGrid || !els.bindingListWrap || !els.bindingPersonaId) return;

  // Count bindings per persona_id
  const bindingCounts = new Map();
  for (const b of state.personaBindings) {
    bindingCounts.set(b.persona_id, (bindingCounts.get(b.persona_id) || 0) + 1);
  }

  // Render persona cards grid
  els.personaGrid.textContent = "";
  if (state.personasLoading && !state.personasLoaded) {
    const loading = document.createElement("div");
    loading.className = "loading-state";
    loading.textContent = "正在加载人格预设列表...";
    els.personaGrid.appendChild(loading);
  } else if (state.personas.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-search";
    empty.textContent = "暂无人格预设，请点击「+ 新建人格」创建。";
    els.personaGrid.appendChild(empty);
  } else {
    for (const persona of state.personas) {
      const isBuiltin = persona.persona_id === "default";
      const isDefaultActive = persona.persona_id === state.defaultPersonaId;
      const pairCount = Math.floor((persona.begin_dialogs || []).length / 2);
      const hasErrorMsg = Boolean(String(persona.custom_error_message || "").trim());
      const hasDirectorCard = Boolean(
        String(persona.director_persona_card || "").trim()
      );
      const bindCount = bindingCounts.get(persona.persona_id) || 0;

      const card = document.createElement("article");
      card.className = "persona-card";
      if (isDefaultActive) {
        card.classList.add("is-default-active");
      }

      const top = document.createElement("div");
      top.className = "persona-card-top";

      const title = document.createElement("h3");
      title.className = "persona-card-id";
      title.textContent = persona.persona_id;

      const badges = document.createElement("div");
      badges.className = "persona-badges";

      if (isBuiltin) {
        const b = document.createElement("span");
        b.className = "persona-badge persona-badge-builtin";
        b.textContent = "系统内置";
        badges.appendChild(b);
      }
      if (isDefaultActive) {
        const b = document.createElement("span");
        b.className = "persona-badge persona-badge-default";
        b.textContent = "当前默认";
        badges.appendChild(b);
      }
      if (pairCount > 0) {
        const b = document.createElement("span");
        b.className = "persona-badge persona-badge-accent";
        b.textContent = `预设对话 ${pairCount} 组`;
        badges.appendChild(b);
      }
      if (hasDirectorCard) {
        const b = document.createElement("span");
        b.className = "persona-badge persona-badge-accent";
        b.textContent = "成对场控卡";
        badges.appendChild(b);
      }
      if (hasErrorMsg) {
        const b = document.createElement("span");
        b.className = "persona-badge persona-badge-warning";
        b.textContent = "报错兜底";
        badges.appendChild(b);
      }
      if (bindCount > 0) {
        const b = document.createElement("span");
        b.className = "persona-badge";
        b.textContent = `绑定 ${bindCount} 个会话`;
        badges.appendChild(b);
      }

      top.append(title, badges);

      const preview = document.createElement("p");
      preview.className = "persona-preview";
      preview.textContent = persona.system_prompt;

      const actions = document.createElement("div");
      actions.className = "persona-card-actions";

      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn btn-secondary btn-sm";
      editBtn.textContent = "编辑";
      editBtn.addEventListener("click", () => {
        openPersonaModal({ mode: "edit", persona });
      });
      actions.appendChild(editBtn);

      if (!isDefaultActive) {
        const setDefBtn = document.createElement("button");
        setDefBtn.type = "button";
        setDefBtn.className = "btn btn-secondary btn-sm";
        setDefBtn.textContent = "设为默认";
        setDefBtn.addEventListener("click", () => {
          void handleSetDefaultPersona(persona.persona_id);
        });
        actions.appendChild(setDefBtn);
      }

      const exportBtn = document.createElement("button");
      exportBtn.type = "button";
      exportBtn.className = "btn btn-secondary btn-sm";
      exportBtn.textContent = "导出 JSON";
      exportBtn.addEventListener("click", () => {
        handleExportPersona(persona);
      });
      actions.appendChild(exportBtn);

      if (!isBuiltin) {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-danger-ghost";
        delBtn.textContent = "删除";
        delBtn.addEventListener("click", () => {
          void handleDeletePersona(persona.persona_id);
        });
        actions.appendChild(delBtn);
      }

      card.append(top, preview, actions);
      els.personaGrid.appendChild(card);
    }
  }

  // Populate binding persona select
  const prevSelected = els.bindingPersonaId.value;
  els.bindingPersonaId.textContent = "";
  for (const persona of state.personas) {
    const opt = document.createElement("option");
    opt.value = persona.persona_id;
    opt.textContent =
      persona.persona_id === state.defaultPersonaId
        ? `${persona.persona_id}（当前默认）`
        : persona.persona_id;
    els.bindingPersonaId.appendChild(opt);
  }
  if (
    prevSelected &&
    state.personas.some((p) => p.persona_id === prevSelected)
  ) {
    els.bindingPersonaId.value = prevSelected;
  }

  // Render bindings list
  els.bindingListWrap.textContent = "";
  if (state.personaBindings.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-hint";
    empty.textContent =
      "暂未配置会话专属绑定，当前所有会话将遵循本地覆写文件或全局默认人格。";
    els.bindingListWrap.appendChild(empty);
    return;
  }

  const table = document.createElement("table");
  table.className = "binding-table";

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const colTitle of ["类型", "目标号", "绑定人格", "更新时间", "操作"]) {
    const th = document.createElement("th");
    th.textContent = colTitle;
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);

  const tbody = document.createElement("tbody");
  for (const binding of state.personaBindings) {
    const tr = document.createElement("tr");

    const tdScope = document.createElement("td");
    const scopeBadge = document.createElement("span");
    scopeBadge.className =
      binding.scope === "group"
        ? "persona-badge persona-badge-accent"
        : "persona-badge persona-badge-builtin";
    scopeBadge.textContent = binding.scope === "group" ? "群聊" : "私聊";
    tdScope.appendChild(scopeBadge);

    const tdTarget = document.createElement("td");
    tdTarget.className = "mono";
    tdTarget.textContent = binding.target_id;

    const tdPersona = document.createElement("td");
    tdPersona.className = "mono";
    tdPersona.textContent = binding.persona_id;

    const tdTime = document.createElement("td");
    tdTime.textContent = formatBindingTimestamp(binding.updated_at);

    const tdAction = document.createElement("td");
    const unbindBtn = document.createElement("button");
    unbindBtn.type = "button";
    unbindBtn.className = "btn btn-danger-ghost";
    unbindBtn.textContent = "解除绑定";
    unbindBtn.addEventListener("click", () => {
      void handleUnbindPersona(binding.scope, binding.target_id);
    });
    tdAction.appendChild(unbindBtn);

    tr.append(tdScope, tdTarget, tdPersona, tdTime, tdAction);
    tbody.appendChild(tr);
  }

  table.append(thead, tbody);
  els.bindingListWrap.appendChild(table);
}

export function formatSpeakerSystemPromptMeta(status, draftText) {
  const savedContent = String(status?.content || "");
  const effectiveText =
    typeof draftText === "string" ? draftText : savedContent;
  const charCount = effectiveText.length;
  const isCustom = Boolean(status?.is_custom ?? status?.isCustom);
  const dirty = effectiveText.trim() !== savedContent.trim();
  return {
    badgeText: isCustom ? "已自定义" : "默认",
    isCustom,
    charCount,
    charCountText: `${charCount} 字`,
    dirty,
  };
}

function renderSpeakerSystemPromptCard({ syncTextarea = false } = {}) {
  const sp = state.speakerSystemPrompt;
  if (syncTextarea && els.speakerSyspromptEditor) {
    els.speakerSyspromptEditor.value = sp.content;
  }
  const currentDraft = els.speakerSyspromptEditor
    ? els.speakerSyspromptEditor.value
    : sp.content;
  const meta = formatSpeakerSystemPromptMeta(sp, currentDraft);
  if (els.speakerSyspromptBadge) {
    els.speakerSyspromptBadge.textContent = meta.badgeText;
    els.speakerSyspromptBadge.classList.toggle("persona-badge-accent", meta.isCustom);
  }
  if (els.speakerSyspromptCount) {
    els.speakerSyspromptCount.textContent = meta.dirty
      ? `${meta.charCountText} · 未保存`
      : meta.charCountText;
  }
  if (els.speakerSyspromptPath) {
    els.speakerSyspromptPath.textContent = sp.path ? `文件：${sp.path}` : "";
  }
  if (els.btnSpeakerSyspromptSave) {
    els.btnSpeakerSyspromptSave.disabled = sp.saving;
  }
  if (els.btnSpeakerSyspromptReset) {
    els.btnSpeakerSyspromptReset.disabled = sp.saving;
  }
}

async function loadSpeakerSystemPrompt() {
  try {
    const res = await apiFetch("/api/prompts/speaker-system");
    if (res.status === 401) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return false;
    }
    if (!res.ok || !res.data) {
      if (els.speakerSyspromptBadge) {
        els.speakerSyspromptBadge.textContent = "加载失败";
      }
      if (els.speakerSyspromptEditor) {
        els.speakerSyspromptEditor.placeholder = "加载系统底座设定失败，请刷新重试。";
      }
      showToast(res.data?.detail || "加载系统底座设定失败。", "danger");
      return false;
    }
    state.speakerSystemPrompt = {
      loaded: true,
      saving: false,
      content: String(res.data.content || ""),
      defaultContent: String(res.data.default_content || ""),
      isCustom: Boolean(res.data.is_custom),
      path: String(res.data.path || ""),
    };
    renderSpeakerSystemPromptCard({ syncTextarea: true });
    return true;
  } catch (err) {
    if (els.speakerSyspromptBadge) {
      els.speakerSyspromptBadge.textContent = "加载失败";
    }
    if (els.speakerSyspromptEditor) {
      els.speakerSyspromptEditor.placeholder = "加载系统底座设定失败，请检查网络连接。";
    }
    showToast(
      `加载系统底座设定失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
    return false;
  }
}

async function saveSpeakerSystemPrompt() {
  if (!els.speakerSyspromptEditor || state.speakerSystemPrompt.saving) return;
  const draft = els.speakerSyspromptEditor.value.trim();
  if (!draft) {
    showToast("系统底座设定不能为空。", "danger");
    return;
  }
  state.speakerSystemPrompt.saving = true;
  renderSpeakerSystemPromptCard();
  try {
    const res = await apiFetch("/api/prompts/speaker-system", {
      method: "PUT",
      body: JSON.stringify({ content: draft }),
    });
    if (res.status === 401) {
      openAuthModal("令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok || !res.data) {
      showToast(res.data?.detail || "保存系统底座设定失败。", "danger");
      return;
    }
    state.speakerSystemPrompt = {
      loaded: true,
      saving: false,
      content: String(res.data.content || ""),
      defaultContent: String(res.data.default_content || ""),
      isCustom: Boolean(res.data.is_custom),
      path: String(res.data.path || ""),
    };
    renderSpeakerSystemPromptCard({ syncTextarea: true });
    showToast("系统底座设定已保存，下一轮对话立即生效。", "success");
  } catch (err) {
    showToast(
      `保存系统底座设定失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.speakerSystemPrompt.saving = false;
    renderSpeakerSystemPromptCard();
  }
}

async function resetSpeakerSystemPrompt() {
  if (state.speakerSystemPrompt.saving) return;
  if (!window.confirm("确认将系统底座设定恢复为内置默认值吗？当前自定义内容将被覆盖。")) {
    return;
  }
  state.speakerSystemPrompt.saving = true;
  renderSpeakerSystemPromptCard();
  try {
    const res = await apiFetch("/api/prompts/speaker-system/reset", {
      method: "POST",
    });
    if (res.status === 401) {
      openAuthModal("令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok || !res.data) {
      showToast(res.data?.detail || "恢复系统默认失败。", "danger");
      return;
    }
    state.speakerSystemPrompt = {
      loaded: true,
      saving: false,
      content: String(res.data.content || ""),
      defaultContent: String(res.data.default_content || ""),
      isCustom: Boolean(res.data.is_custom),
      path: String(res.data.path || ""),
    };
    renderSpeakerSystemPromptCard({ syncTextarea: true });
    showToast("已恢复系统底座默认设定。", "success");
  } catch (err) {
    showToast(
      `恢复系统默认失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.speakerSystemPrompt.saving = false;
    renderSpeakerSystemPromptCard();
  }
}

async function loadPersonas() {
  state.personasLoading = true;
  if (!state.personasLoaded) {
    renderPersonasView();
  }
  try {
    const [res] = await Promise.all([
      apiFetch("/api/personas"),
      loadSpeakerSystemPrompt(),
    ]);
    if (res.status === 401) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return false;
    }
    if (!res.ok || !res.data) {
      showToast(res.data?.detail || "加载人格预设失败。", "danger");
      return false;
    }
    state.personas = Array.isArray(res.data.personas) ? res.data.personas : [];
    state.personaBindings = Array.isArray(res.data.bindings)
      ? res.data.bindings
      : [];
    state.defaultPersonaId =
      typeof res.data.default_persona_id === "string" &&
      res.data.default_persona_id.trim()
        ? res.data.default_persona_id.trim()
        : "default";
    state.personasLoaded = true;
    renderPersonasView();
    syncReplyRefPersonaOptions();
    void loadReplyRefs();
    return true;
  } catch (err) {
    showToast(
      `加载人格预设时发生网络错误：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
    return false;
  } finally {
    state.personasLoading = false;
  }
}

/* ---------- Sticker Library Manager ---------- */

function stopStickerPolling() {
  if (state.stickerPollTimer !== null) {
    window.clearTimeout(state.stickerPollTimer);
    state.stickerPollTimer = null;
  }
}

function hasInflightStickerWrites() {
  return (
    state.stickerInflightIds.size > 0 || Boolean(state.stickerModal?.saving)
  );
}

function scheduleStickerPolling() {
  stopStickerPolling();
  if (state.activePage === "stickers" && state.stickerImportJob?.running) {
    state.stickerPollTimer = window.setTimeout(() => {
      if (hasInflightStickerWrites()) {
        scheduleStickerPolling();
        return;
      }
      void loadStickers({ silent: true });
    }, 1500);
  }
}

const STICKER_IMAGE_CACHE_MAX_SIZE = 256;
const STICKER_RENDER_BATCH_SIZE = 36;
export const STICKER_HOT_RENDER_BATCH_SIZE = 36;
const STICKER_BATCH_DELETE_CHUNK_SIZE = 200;

export function computeHotStickerBatchSlice(
  totalCount,
  renderedCount = 0,
  batchSize = STICKER_HOT_RENDER_BATCH_SIZE
) {
  const total = Math.max(0, Math.trunc(Number(totalCount) || 0));
  const current = Math.min(total, Math.max(0, Math.trunc(Number(renderedCount) || 0)));
  const step = Math.max(1, Math.trunc(Number(batchSize) || STICKER_HOT_RENDER_BATCH_SIZE));
  const nextEnd = Math.min(total, current + step);
  const remaining = Math.max(0, total - current);
  const remainingAfterNext = Math.max(0, total - nextEnd);
  return {
    total,
    current,
    nextEnd,
    remaining,
    remainingAfterNext,
    hasMore: remaining > 0,
    buttonLabel: remaining > 0 ? `加载更多（剩余 ${remaining} 张）` : "已全部加载",
  };
}

function clearStickerImageCache() {
  for (const objUrl of state.stickerImageCache.values()) {
    URL.revokeObjectURL(objUrl);
  }
  state.stickerImageCache.clear();
  state.stickerImageInflight.clear();
}

function revokeStickerImageCacheById(stickerId) {
  const prefix = `${stickerId}:`;
  for (const [key, objUrl] of Array.from(state.stickerImageCache.entries())) {
    if (key === stickerId || String(key).startsWith(prefix)) {
      URL.revokeObjectURL(objUrl);
      state.stickerImageCache.delete(key);
    }
  }
}

function releasePendingStickerImages() {
  if (state.stickerImageAbortController) {
    try {
      state.stickerImageAbortController.abort();
    } catch {
      // ignore abort errors
    }
    state.stickerImageAbortController = null;
  }
  state.stickerImageInflight.clear();
  if (state.stickerLoadMoreObserver) {
    try {
      state.stickerLoadMoreObserver.disconnect();
    } catch {
      // ignore observer errors
    }
    state.stickerLoadMoreObserver = null;
  }
  if (els.stickerGrid && typeof els.stickerGrid.querySelectorAll === "function") {
    for (const img of els.stickerGrid.querySelectorAll("img.sticker-thumb")) {
      if (!img.complete || img.naturalWidth === 0) {
        img.dataset.stickerId = "";
        img.dataset.stickerCacheKey = "";
        img.removeAttribute("src");
      }
    }
  }
}

function getStickerFilterSnapshot() {
  return {
    category: state.stickerCategory || "",
    source: state.stickerSource || "",
    q: state.stickerSearch || "",
    includeDisabled: Boolean(state.stickerIncludeDisabled),
  };
}

function getStickerFilterKey(snap = getStickerFilterSnapshot()) {
  return JSON.stringify([
    snap.category,
    snap.source,
    snap.q,
    Boolean(snap.includeDisabled),
  ]);
}

function invalidateStickerLoads() {
  state.stickerLoadSeq += 1;
  state.stickerListLoading = false;
  if (state.stickerListAbortController) {
    try {
      state.stickerListAbortController.abort();
    } catch {
      // ignore abort errors
    }
    state.stickerListAbortController = null;
  }
  syncStickerFilterActionButtons();
}

function applyStickerCategoriesFromResponse(resCategories) {
  const prevCategory = state.stickerCategory;
  if (Array.isArray(resCategories)) {
    state.stickerCategories = resCategories;
  } else if (
    !state.stickerCategory &&
    !state.stickerSource &&
    !state.stickerSearch &&
    state.stickerIncludeDisabled
  ) {
    state.stickerCategories = deriveStickerCategories(state.stickers);
  } else {
    return false;
  }
  const activeCategoryCleared =
    Boolean(prevCategory) && !state.stickerCategories.includes(prevCategory);
  if (activeCategoryCleared) {
    state.stickerCategory = "";
  }
  renderStickerCategories();
  return activeCategoryCleared;
}

function rebindReleasedStickerImages() {
  if (!els.stickerGrid || typeof els.stickerGrid.querySelectorAll !== "function") {
    return;
  }
  if (
    !state.stickerImageAbortController ||
    state.stickerImageAbortController.signal?.aborted
  ) {
    state.stickerImageAbortController =
      typeof AbortController !== "undefined" ? new AbortController() : null;
  }
  const signal = state.stickerImageAbortController?.signal || null;
  const byId = new Map(state.stickers.map((s) => [String(s.id), s]));
  const released = els.stickerGrid.querySelectorAll("img.sticker-thumb:not([src])");
  for (const img of released) {
    const card = typeof img.closest === "function" ? img.closest(".sticker-card") : null;
    const sid = card?.dataset?.stickerId || img.dataset?.stickerId || "";
    const rec = byId.get(String(sid));
    if (!rec) continue;
    bindStickerImageSrc(img, rec.id, {
      preview: true,
      imageV: rec.image_v || "",
      signal,
    });
  }
  setupStickerLoadMoreObserver();
}

function bindStickerImageSrc(
  imgEl,
  stickerId,
  { preview = true, imageV = "", signal = null } = {}
) {
  const url = buildStickerImageUrl(stickerId, { preview, imageV });
  const cacheKey = buildStickerImageCacheKey(stickerId, { preview, imageV });
  const token = getAuthToken();
  imgEl.dataset.stickerId = String(stickerId);
  imgEl.dataset.stickerCacheKey = cacheKey;
  if (!token) {
    imgEl.src = url;
    return;
  }
  const cached = state.stickerImageCache.get(cacheKey);
  if (cached) {
    state.stickerImageCache.delete(cacheKey);
    state.stickerImageCache.set(cacheKey, cached);
    imgEl.src = cached;
    return;
  }
  let inflight = state.stickerImageInflight.get(cacheKey);
  if (!inflight) {
    const authSnapshot = token;
    const fetchOpts = { headers: { Authorization: `Bearer ${authSnapshot}` } };
    if (signal) fetchOpts.signal = signal;
    inflight = fetch(url, fetchOpts)
      .then((resp) => (resp.ok ? resp.blob() : null))
      .then((blob) => {
        if (!blob || getAuthToken() !== authSnapshot) return null;
        const existing = state.stickerImageCache.get(cacheKey);
        if (existing) {
          state.stickerImageCache.delete(cacheKey);
          state.stickerImageCache.set(cacheKey, existing);
          return existing;
        }
        const objUrl = URL.createObjectURL(blob);
        state.stickerImageCache.set(cacheKey, objUrl);
        while (state.stickerImageCache.size > STICKER_IMAGE_CACHE_MAX_SIZE) {
          const oldestKey = state.stickerImageCache.keys().next().value;
          const oldestUrl = state.stickerImageCache.get(oldestKey);
          state.stickerImageCache.delete(oldestKey);
          if (oldestUrl) URL.revokeObjectURL(oldestUrl);
        }
        return objUrl;
      })
      .catch(() => null)
      .finally(() => {
        if (state.stickerImageInflight.get(cacheKey) === inflight) {
          state.stickerImageInflight.delete(cacheKey);
        }
      });
    state.stickerImageInflight.set(cacheKey, inflight);
  }
  inflight.then((objUrl) => {
    if (!objUrl || imgEl.dataset.stickerCacheKey !== cacheKey) return;
    imgEl.src = objUrl;
  });
}

function syncStickerImportDrawerDom() {
  const isReplay =
    Boolean(state.chatReplayRunId) || Boolean(stickerCopilotState.readOnly);
  const isRunning = Boolean(state.stickerImportJob?.running);
  const expanded = !isReplay && (Boolean(state.stickerImportDrawerOpen) || isRunning);
  if (els.btnStickerImportToggle) {
    els.btnStickerImportToggle.classList.toggle("hidden", isReplay);
    els.btnStickerImportToggle.setAttribute("aria-expanded", expanded ? "true" : "false");
    els.btnStickerImportToggle.classList.toggle("active", expanded);
  }
  if (els.stickerImportDrawer) {
    els.stickerImportDrawer.classList.toggle("hidden", !expanded);
  }
}

function setStickerImportDrawerOpen(open) {
  state.stickerImportDrawerOpen = Boolean(open);
  syncStickerImportDrawerDom();
}

function renderStickerImportJob() {
  const job = state.stickerImportJob;
  if (!els.stickerImportProgress) {
    syncStickerImportDrawerDom();
    return;
  }
  if (!job || !job.running) {
    els.stickerImportProgress.classList.add("hidden");
    if (els.btnStickerImport) {
      els.btnStickerImport.disabled = false;
      els.btnStickerImport.textContent = "导入并识图向量化";
    }
    syncStickerImportDrawerDom();
    return;
  }
  els.stickerImportProgress.classList.remove("hidden");
  const done = Number(job.done) || 0;
  const total = Number(job.total) || 0;
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
  els.stickerImportText.textContent =
    total > 0
      ? `正在导入并识图向量化：${done} / ${total}（${job.pack_dir || ""}）`
      : `正在扫描表情包目录：${job.pack_dir || ""}...`;
  els.stickerImportPct.textContent = `${pct}%`;
  els.stickerImportBar.style.width = `${pct}%`;
  if (els.btnStickerImport) {
    els.btnStickerImport.disabled = true;
    els.btnStickerImport.textContent = "导入中...";
  }
  syncStickerImportDrawerDom();
}

function renderStickerCategories() {
  if (!els.stickerCategoryFilter) return;
  const prev = state.stickerCategory;
  els.stickerCategoryFilter.textContent = "";
  const allOpt = document.createElement("option");
  allOpt.value = "";
  allOpt.textContent = "全部分类";
  els.stickerCategoryFilter.appendChild(allOpt);
  for (const cat of state.stickerCategories) {
    const opt = document.createElement("option");
    opt.value = cat;
    opt.textContent = cat;
    els.stickerCategoryFilter.appendChild(opt);
  }
  const nextVal = state.stickerCategories.includes(prev) ? prev : "";
  if (prev && !nextVal) {
    state.stickerCategory = "";
  }
  els.stickerCategoryFilter.value = nextVal;
}

function updateStickerCountBadge() {
  const total = state.stickers.length;
  const enabledCount = state.stickers.filter((s) => s.enabled).length;
  if (els.stickerCountBadge) {
    els.stickerCountBadge.textContent = `共 ${total} 张 · 已启用 ${enabledCount} 张`;
  }
  if (els.btnStickerTabLibrary) {
    els.btnStickerTabLibrary.textContent = `表情包库 (${total})`;
  }
  if (els.btnStickerTabHot) {
    const hotCount = Number.isFinite(state.stickerHotObsCount)
      ? Math.max(0, Math.trunc(state.stickerHotObsCount))
      : state.stickerHotTotalCount;
    els.btnStickerTabHot.textContent = `群聊热门榜 (${hotCount})`;
  }
  if (els.stickerDailyQuotaBadge) {
    const hasQuota =
      Number.isFinite(state.stickerAutoCollectDailyUsed) &&
      Number.isFinite(state.stickerAutoCollectDailyLimit);
    els.stickerDailyQuotaBadge.classList.toggle("hidden", !hasQuota);
    if (hasQuota) {
      const used = Math.max(0, Math.trunc(state.stickerAutoCollectDailyUsed));
      const limit = Math.max(0, Math.trunc(state.stickerAutoCollectDailyLimit));
      const reached = limit > 0 && used >= limit;
      els.stickerDailyQuotaBadge.textContent = formatStickerDailyQuotaLabel(
        used,
        limit
      );
      els.stickerDailyQuotaBadge.classList.toggle("persona-badge-warning", reached);
      els.stickerDailyQuotaBadge.classList.toggle("persona-badge-default", !reached);
      els.stickerDailyQuotaBadge.title =
        limit > 0
          ? "今日已自动新增表情包数 / 每日上限（按本地 00:00 重置，当天删除不退还额度）"
          : "今日已自动新增表情包数（当前不限每日上限）";
    }
  }
}

function syncStickerBatchBarDom() {
  const validIds = new Set(state.stickers.map((s) => s.id));
  for (const id of Array.from(state.stickerSelectedIds)) {
    if (!validIds.has(id)) state.stickerSelectedIds.delete(id);
  }
  const selectedCount = state.stickerSelectedIds.size;
  const hasSelection = selectedCount > 0;
  const showBatchBar = state.stickerBatchMode || hasSelection;
  const isReplay =
    Boolean(state.chatReplayRunId) || Boolean(stickerCopilotState.readOnly);
  if (els.stickerGrid) {
    els.stickerGrid.classList.toggle("is-batch-mode", state.stickerBatchMode);
    els.stickerGrid.classList.toggle("has-selection", hasSelection);
  }
  if (els.btnStickerBatchMode) {
    els.btnStickerBatchMode.textContent = "批量管理";
    els.btnStickerBatchMode.classList.toggle("hidden", showBatchBar);
    els.btnStickerBatchMode.classList.toggle("active", showBatchBar);
  }
  syncStickerImportDrawerDom();
  if (els.stickerBatchBar) {
    els.stickerBatchBar.classList.toggle("hidden", !showBatchBar);
  }
  if (els.stickerBatchCount) {
    els.stickerBatchCount.textContent = `已选 ${selectedCount} 张`;
  }
  const loadedCount = Math.min(state.stickers.length, state.stickerRenderedCount);
  if (els.btnStickerSelectAll) {
    els.btnStickerSelectAll.textContent = `全选当前（${loadedCount} 张）`;
  }
  if (els.btnStickerSelectAllFiltered) {
    els.btnStickerSelectAllFiltered.textContent = `全选筛选结果（${state.stickers.length} 张）`;
  }
  if (els.btnStickerBatchCopilot) {
    const synced = isStickerListSyncedWithFilter(
      state.stickersLoaded,
      state.stickerLastFilterKey,
      getStickerFilterKey(),
      state.stickerListLoading
    );
    els.btnStickerBatchCopilot.textContent = `交给助手修改 (${selectedCount} 张)`;
    els.btnStickerBatchCopilot.classList.toggle("hidden", isReplay);
    els.btnStickerBatchCopilot.disabled = selectedCount === 0 || !synced || isReplay;
  }
  const writeBtns = [
    els.btnStickerBatchPin,
    els.btnStickerBatchUnpin,
    els.btnStickerBatchEnable,
    els.btnStickerBatchDisable,
    els.btnStickerBatchDelete,
  ];
  for (const btn of writeBtns) {
    if (!btn) continue;
    btn.classList.toggle("hidden", isReplay);
    btn.disabled = selectedCount === 0 || isReplay;
  }
  syncStickerFilterActionButtons();
}

function syncStickerFilterActionButtons() {
  const synced = isStickerListSyncedWithFilter(
    state.stickersLoaded,
    state.stickerLastFilterKey,
    getStickerFilterKey(),
    state.stickerListLoading
  );
  const canUseFiltered = synced && state.stickers.length > 0;
  const isReplay =
    Boolean(state.chatReplayRunId) || Boolean(stickerCopilotState.readOnly);
  if (els.btnStickerSelectAllFiltered) {
    els.btnStickerSelectAllFiltered.disabled = !canUseFiltered;
  }
  if (els.btnStickerBatchCopilot) {
    els.btnStickerBatchCopilot.disabled =
      state.stickerSelectedIds.size === 0 || !synced || isReplay;
  }
}

function _syncStickerCardSelectionDom(cardEl, selected) {
  if (!cardEl) return;
  cardEl.classList.toggle("is-selected", selected);
  const selBtn = cardEl.querySelector?.(".sticker-select-btn");
  if (selBtn) {
    selBtn.setAttribute("aria-pressed", selected ? "true" : "false");
  }
}

function _syncAllRenderedStickerSelectionDom() {
  if (!els.stickerGrid || typeof els.stickerGrid.querySelectorAll !== "function") return;
  for (const card of els.stickerGrid.querySelectorAll(".sticker-card")) {
    const cid = Number(card.dataset.stickerId);
    _syncStickerCardSelectionDom(card, state.stickerSelectedIds.has(cid));
  }
}

function setStickerBatchMode(enabled) {
  state.stickerBatchMode = Boolean(enabled);
  if (!state.stickerBatchMode) {
    state.stickerSelectedIds.clear();
    state.stickerLastSelectedId = null;
    _syncAllRenderedStickerSelectionDom();
  }
  syncStickerBatchBarDom();
}

function toggleStickerSelected(
  stickerId,
  cardEl = null,
  { shiftKey = false } = {}
) {
  const targetSelected = !state.stickerSelectedIds.has(stickerId);
  if (shiftKey && state.stickerLastSelectedId !== null) {
    const renderedIds = state.stickers
      .slice(0, state.stickerRenderedCount)
      .map((s) => s.id);
    const rangeIds = computeStickerShiftRangeIds(
      renderedIds,
      state.stickerLastSelectedId,
      stickerId
    );
    for (const rid of rangeIds) {
      if (targetSelected) {
        state.stickerSelectedIds.add(rid);
      } else {
        state.stickerSelectedIds.delete(rid);
      }
    }
    _syncAllRenderedStickerSelectionDom();
  } else {
    if (targetSelected) {
      state.stickerSelectedIds.add(stickerId);
    } else {
      state.stickerSelectedIds.delete(stickerId);
    }
    const targetCard =
      cardEl ||
      els.stickerGrid?.querySelector(
        `.sticker-card[data-sticker-id="${String(stickerId)}"]`
      );
    _syncStickerCardSelectionDom(targetCard, targetSelected);
  }
  state.stickerLastSelectedId = stickerId;
  syncStickerBatchBarDom();
}

function syncStickerLoadMoreDom() {
  const remaining = Math.max(0, state.stickers.length - state.stickerRenderedCount);
  if (els.stickerLoadMoreWrap) {
    els.stickerLoadMoreWrap.classList.toggle("hidden", remaining === 0);
  }
  if (els.btnStickerLoadMore && remaining > 0) {
    els.btnStickerLoadMore.textContent = `加载更多（剩余 ${remaining} 张）`;
  }
  if (remaining === 0 && state.stickerLoadMoreObserver) {
    try {
      state.stickerLoadMoreObserver.disconnect();
    } catch {
      // ignore
    }
    state.stickerLoadMoreObserver = null;
  }
}

function buildStickerCard(item, { imageSignal = null } = {}) {
  const card = document.createElement("article");
  const isSelected = state.stickerSelectedIds.has(item.id);
  const isPinned = Boolean(item.pinned);
  card.className = `sticker-card${item.enabled ? "" : " is-disabled"}${
    isPinned ? " is-pinned" : ""
  }${isSelected ? " is-selected" : ""}`;
  card.dataset.stickerId = String(item.id);

  const selectBtn = document.createElement("button");
  selectBtn.type = "button";
  selectBtn.className = "sticker-select-btn";
  selectBtn.textContent = "✓";
  selectBtn.setAttribute("aria-pressed", isSelected ? "true" : "false");
  selectBtn.setAttribute("aria-label", `选择表情包 #${item.id}`);
  selectBtn.title = "点击选择（支持 Shift+点击 连选）";
  selectBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    toggleStickerSelected(item.id, card, { shiftKey: Boolean(ev.shiftKey) });
  });
  card.appendChild(selectBtn);

  card.addEventListener("click", (ev) => {
    if (!state.stickerBatchMode && state.stickerSelectedIds.size === 0) return;
    if (
      ev.target &&
      typeof ev.target.closest === "function" &&
      ev.target.closest("button, a, input, label")
    ) {
      return;
    }
    toggleStickerSelected(item.id, card, { shiftKey: Boolean(ev.shiftKey) });
  });

  const thumbWrap = document.createElement("div");
  thumbWrap.className = "sticker-thumb-wrap";
  const img = document.createElement("img");
  img.className = "sticker-thumb";
  img.loading = "lazy";
  img.alt = item.description || `表情包 #${item.id}`;
  bindStickerImageSrc(img, item.id, {
    preview: true,
    imageV: item.image_v || "",
    signal: imageSignal,
  });
  thumbWrap.appendChild(img);

  const metaRow = document.createElement("div");
  metaRow.className = "sticker-meta-row";
  const idBadge = document.createElement("span");
  idBadge.className = "persona-badge sticker-id-badge mono";
  idBadge.textContent = `#${item.id}`;
  const catPill = document.createElement("span");
  catPill.className = "persona-badge";
  catPill.textContent = item.category || "未分类";
  const srcKey = String(item.source || "manual").trim().toLowerCase();
  const srcPill = document.createElement("span");
  srcPill.className = `persona-badge sticker-source-badge${
    srcKey === "auto_tool" || srcKey === "auto_popular" ? " is-auto" : ""
  }`;
  srcPill.textContent = formatStickerSourceLabel(srcKey);
  const vecPill = document.createElement("span");
  vecPill.className = item.has_embedding
    ? "persona-badge persona-badge-default"
    : "persona-badge persona-badge-warning";
  vecPill.textContent = item.has_embedding ? "已向量化" : "仅词法";
  metaRow.append(idBadge, catPill, srcPill, vecPill);

  const desc = document.createElement("p");
  desc.className = "sticker-desc";
  desc.textContent = item.description || "（暂无描述）";
  desc.title = item.description || "";

  card.append(thumbWrap, metaRow, desc);

  if (item.ocr_text) {
    const ocr = document.createElement("div");
    ocr.className = "sticker-ocr";
    ocr.textContent = `配字：${item.ocr_text}`;
    ocr.title = item.ocr_text;
    card.appendChild(ocr);
  }

  if (Array.isArray(item.emotion_tags) && item.emotion_tags.length > 0) {
    const chips = document.createElement("div");
    chips.className = "sticker-chips";
    for (const tag of item.emotion_tags) {
      const chip = document.createElement("span");
      chip.className = "sticker-chip";
      chip.textContent = tag;
      chips.appendChild(chip);
    }
    card.appendChild(chips);
  }

  const foot = document.createElement("div");
  foot.className = "sticker-foot";
  const statsWrap = document.createElement("div");
  statsWrap.className = "sticker-foot-stats";
  const count = document.createElement("span");
  count.className = "sticker-use-count";
  count.textContent = `使用 ${item.use_count || 0} 次`;
  statsWrap.appendChild(count);
  const heatText = formatStickerGroupHeatLabel(
    item.group_seen_count,
    item.group_speaker_count
  );
  if (heatText) {
    const heatEl = document.createElement("span");
    heatEl.className = "sticker-group-heat";
    heatEl.textContent = heatText;
    statsWrap.appendChild(heatEl);
  }

  const actions = document.createElement("div");
  actions.className = "sticker-actions";

  const quoteBtn = document.createElement("button");
  quoteBtn.type = "button";
  quoteBtn.className = "btn btn-secondary btn-sm sticker-quote-btn";
  quoteBtn.dataset.stickerAction = "quote";
  quoteBtn.textContent = "引用";
  quoteBtn.title = `引用 #${item.id} 到右侧表情包助手`;
  quoteBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    quoteStickersToCopilot([item.id]);
  });

  const pinBtn = document.createElement("button");
  pinBtn.type = "button";
  pinBtn.className = `btn btn-secondary btn-sm sticker-pin-btn${isPinned ? " is-pinned" : ""}`;
  pinBtn.dataset.stickerAction = "pin";
  pinBtn.setAttribute("aria-pressed", isPinned ? "true" : "false");
  pinBtn.textContent = isPinned ? "已锁定" : "锁定";
  pinBtn.addEventListener("click", () => {
    void handleToggleStickerPinned(item);
  });

  const toggleBtn = document.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.className = "btn btn-secondary btn-sm";
  toggleBtn.dataset.stickerAction = "toggle";
  toggleBtn.textContent = item.enabled ? "禁用" : "启用";
  toggleBtn.addEventListener("click", () => {
    void handleToggleStickerEnabled(item);
  });

  const editBtn = document.createElement("button");
  editBtn.type = "button";
  editBtn.className = "btn btn-secondary btn-sm";
  editBtn.dataset.stickerAction = "edit";
  editBtn.textContent = "编辑";
  editBtn.addEventListener("click", () => {
    openStickerModal(item);
  });

  const delBtn = document.createElement("button");
  delBtn.type = "button";
  delBtn.className = "btn btn-danger-ghost btn-sm";
  delBtn.dataset.stickerAction = "delete";
  delBtn.textContent = "删除";
  delBtn.addEventListener("click", () => {
    void handleDeleteSticker(item);
  });

  actions.append(quoteBtn, pinBtn, toggleBtn, editBtn, delBtn);
  foot.append(statsWrap, actions);
  card.appendChild(foot);
  return card;
}

function appendMoreStickers() {
  if (!els.stickerGrid) return;
  const total = state.stickers.length;
  if (state.stickerRenderedCount >= total) {
    syncStickerLoadMoreDom();
    return;
  }
  const nextEnd = Math.min(total, state.stickerRenderedCount + STICKER_RENDER_BATCH_SIZE);
  const signal = state.stickerImageAbortController?.signal || null;
  const frag = document.createDocumentFragment();
  for (let i = state.stickerRenderedCount; i < nextEnd; i += 1) {
    frag.appendChild(buildStickerCard(state.stickers[i], { imageSignal: signal }));
  }
  els.stickerGrid.appendChild(frag);
  state.stickerRenderedCount = nextEnd;
  syncStickerLoadMoreDom();
  syncStickerBatchBarDom();
}

function setupStickerLoadMoreObserver() {
  if (state.stickerLoadMoreObserver) {
    try {
      state.stickerLoadMoreObserver.disconnect();
    } catch {
      // ignore
    }
    state.stickerLoadMoreObserver = null;
  }
  if (
    typeof IntersectionObserver === "undefined" ||
    !els.stickerLoadMoreWrap ||
    state.stickerRenderedCount >= state.stickers.length
  ) {
    return;
  }
  const observer = new IntersectionObserver(
    (entries) => {
      if (state.activePage !== "stickers") return;
      if (entries.some((e) => e.isIntersecting)) {
        appendMoreStickers();
      }
    },
    { rootMargin: "240px 0px" }
  );
  observer.observe(els.stickerLoadMoreWrap);
  state.stickerLoadMoreObserver = observer;
}

function renderStickersView({ keepRenderedCount = false } = {}) {
  if (!els.stickerGrid) return;
  renderStickerCategories();
  renderStickerImportJob();
  updateStickerCountBadge();
  syncStickerBatchBarDom();

  releasePendingStickerImages();
  const total = state.stickers.length;
  els.stickerGrid.textContent = "";
  if (total === 0) {
    state.stickerRenderedCount = 0;
    const empty = document.createElement("div");
    empty.className = "empty-search";
    empty.textContent = "暂无符合条件的表情包，可在上方输入表情包目录导入或同步 QQ 收藏。";
    els.stickerGrid.appendChild(empty);
    syncStickerLoadMoreDom();
    return;
  }

  state.stickerImageAbortController =
    typeof AbortController !== "undefined" ? new AbortController() : null;
  const signal = state.stickerImageAbortController?.signal || null;
  const targetCount = keepRenderedCount
    ? Math.min(total, Math.max(STICKER_RENDER_BATCH_SIZE, state.stickerRenderedCount))
    : Math.min(total, STICKER_RENDER_BATCH_SIZE);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < targetCount; i += 1) {
    frag.appendChild(buildStickerCard(state.stickers[i], { imageSignal: signal }));
  }
  els.stickerGrid.appendChild(frag);
  state.stickerRenderedCount = targetCount;
  syncStickerLoadMoreDom();
  setupStickerLoadMoreObserver();
}

async function loadStickers({ silent = false, prefetchedRes = null } = {}) {
  if (silent && !prefetchedRes && hasInflightStickerWrites()) {
    scheduleStickerPolling();
    return false;
  }
  const filterSnap = getStickerFilterSnapshot();
  const filterKey = getStickerFilterKey(filterSnap);
  const filterChanged = state.stickerLastFilterKey !== filterKey;

  if (prefetchedRes) {
    const prefetchFilterKey = prefetchedRes.__stickerFilterKey;
    const prefetchLoadSeq = prefetchedRes.__stickerLoadSeq;
    const filterMismatch =
      typeof prefetchFilterKey === "string" && prefetchFilterKey !== filterKey;
    const superseded =
      typeof prefetchLoadSeq === "number" && prefetchLoadSeq !== state.stickerLoadSeq;
    if (filterMismatch || superseded) {
      return false;
    }
  }

  invalidateStickerLoads();
  const reqSeq = state.stickerLoadSeq;
  const listController =
    typeof AbortController !== "undefined" ? new AbortController() : null;
  state.stickerListAbortController = listController;
  state.stickerListLoading = true;
  syncStickerFilterActionButtons();

  const params = new URLSearchParams();
  if (filterSnap.category) params.set("category", filterSnap.category);
  if (filterSnap.source) params.set("source", filterSnap.source);
  if (filterSnap.q) params.set("q", filterSnap.q);
  params.set("include_disabled", filterSnap.includeDisabled ? "true" : "false");

  if (!state.stickersLoaded && state.stickers.length === 0 && els.stickerGrid && !prefetchedRes) {
    els.stickerGrid.textContent = "";
    const loading = document.createElement("div");
    loading.className = "loading-state";
    loading.textContent = "正在加载表情包图库...";
    els.stickerGrid.appendChild(loading);
  } else if (state.stickersLoaded && state.stickers.length > 0 && !filterChanged) {
    // SWR tab-switch: rebind only images without src in-place and restore observer.
    rebindReleasedStickerImages();
  }

  try {
    let res;
    if (prefetchedRes && !prefetchedRes.__error) {
      res = prefetchedRes;
    } else if (prefetchedRes && prefetchedRes.__error) {
      throw prefetchedRes.__error;
    } else {
      const fetchOpts = listController ? { signal: listController.signal } : {};
      res = await apiFetch(`/api/stickers?${params.toString()}`, fetchOpts);
    }
    if (
      reqSeq !== state.stickerLoadSeq ||
      getStickerFilterKey(getStickerFilterSnapshot()) !== filterKey
    ) {
      return false;
    }
    if (res.status === 401) {
      stopStickerPolling();
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return false;
    }
    if (!res.ok || !res.data) {
      if (!silent) showToast(res.data?.detail || "加载表情包列表失败。", "danger");
      return false;
    }
    const prevStickers = state.stickers;
    const nextStickers = Array.isArray(res.data.stickers) ? res.data.stickers : [];
    const hadLoadedBefore = state.stickersLoaded;
    state.stickers = nextStickers;
    state.stickersLoaded = true;
    if (typeof res.data.vision_available === "boolean") {
      state.stickerVisionAvailable = res.data.vision_available;
    }
    if (
      typeof res.data.auto_collect_daily_used === "number" &&
      Number.isFinite(res.data.auto_collect_daily_used)
    ) {
      state.stickerAutoCollectDailyUsed = res.data.auto_collect_daily_used;
    }
    if (
      typeof res.data.auto_collect_daily_limit === "number" &&
      Number.isFinite(res.data.auto_collect_daily_limit)
    ) {
      state.stickerAutoCollectDailyLimit = res.data.auto_collect_daily_limit;
    }
    if (typeof res.data.auto_collect_popular_enabled === "boolean") {
      state.stickerHotPopularEnabled = res.data.auto_collect_popular_enabled;
    }
    if (
      typeof res.data.hot_observations_count === "number" &&
      Number.isFinite(res.data.hot_observations_count)
    ) {
      state.stickerHotObsCount = res.data.hot_observations_count;
    }
    state.stickerLastFilterKey = filterKey;
    state.stickerCategories = Array.isArray(res.data.categories)
      ? res.data.categories
      : [];
    const job = res.data.import_job || null;
    state.stickerImportJob = job;

    if (state.stickerWasImporting && job && !job.running) {
      state.stickerWasImporting = false;
      if (job.error) {
        showToast(job.error, "danger", 5500);
      } else if (job.result) {
        const r = job.result;
        showToast(
          `导入完成：共 ${r.total} 张，新增 ${r.added}，跳过 ${r.skipped}，拒绝 ${r.rejected}，失败 ${r.failed}。`,
          "success",
          5500
        );
      }
    } else if (job?.running) {
      state.stickerWasImporting = true;
    }

    const sameList =
      hadLoadedBefore &&
      !filterChanged &&
      areStickerListsEqual(prevStickers, nextStickers) &&
      Boolean(els.stickerGrid?.querySelector(".sticker-card"));
    if (sameList) {
      renderStickerCategories();
      renderStickerImportJob();
      updateStickerCountBadge();
      syncStickerBatchBarDom();
      syncStickerLoadMoreDom();
      rebindReleasedStickerImages();
    } else {
      renderStickersView({ keepRenderedCount: !filterChanged && hadLoadedBefore });
    }
    scheduleStickerPolling();
    void ensureStickerCopilotLoaded();
    return true;
  } catch (err) {
    if (
      err?.name === "AbortError" ||
      reqSeq !== state.stickerLoadSeq
    ) {
      return false;
    }
    if (!silent) {
      showToast(
        `加载表情包时发生网络错误：${err instanceof Error ? err.message : String(err)}`,
        "danger"
      );
    }
    return false;
  } finally {
    if (state.stickerListAbortController === listController) {
      state.stickerListAbortController = null;
    }
    if (reqSeq === state.stickerLoadSeq) {
      state.stickerListLoading = false;
      syncStickerFilterActionButtons();
    }
  }
}

function setStickerModalError(msg) {
  if (!els.stickerModalError) return;
  els.stickerModalError.textContent = msg || "";
  els.stickerModalError.classList.toggle("hidden", !msg);
}

function bindHotMediaImageSrc(imgEl, mediaUrl, fallbackEl) {
  const resolvedUrl = withReplayRunIdUrl(mediaUrl);
  const cacheKey = `hot:${resolvedUrl}`;
  const token = getAuthToken();
  imgEl.dataset.stickerCacheKey = cacheKey;
  const showFallback = () => {
    imgEl.classList.add("hidden");
    if (fallbackEl) fallbackEl.classList.remove("hidden");
  };
  imgEl.addEventListener("error", showFallback, { once: true });
  if (!token) {
    imgEl.src = resolvedUrl;
    return;
  }
  const cached = state.stickerImageCache.get(cacheKey);
  if (cached) {
    imgEl.src = cached;
    return;
  }
  let inflight = state.stickerImageInflight.get(cacheKey);
  if (!inflight) {
    const authSnapshot = token;
    inflight = fetch(resolvedUrl, {
      headers: { Authorization: `Bearer ${authSnapshot}` },
    })
      .then((resp) => (resp.ok ? resp.blob() : null))
      .then((blob) => {
        if (!blob || getAuthToken() !== authSnapshot) return null;
        const objUrl = URL.createObjectURL(blob);
        state.stickerImageCache.set(cacheKey, objUrl);
        while (state.stickerImageCache.size > STICKER_IMAGE_CACHE_MAX_SIZE) {
          const oldestKey = state.stickerImageCache.keys().next().value;
          const oldestUrl = state.stickerImageCache.get(oldestKey);
          state.stickerImageCache.delete(oldestKey);
          if (oldestUrl) URL.revokeObjectURL(oldestUrl);
        }
        return objUrl;
      })
      .catch(() => null)
      .finally(() => {
        if (state.stickerImageInflight.get(cacheKey) === inflight) {
          state.stickerImageInflight.delete(cacheKey);
        }
      });
    state.stickerImageInflight.set(cacheKey, inflight);
  }
  inflight.then((objUrl) => {
    if (imgEl.dataset.stickerCacheKey !== cacheKey) return;
    if (!objUrl) {
      showFallback();
      return;
    }
    imgEl.src = objUrl;
  });
}

function renderHotGroupFilter() {
  if (!els.stickerHotGroupFilter) return;
  const prev = state.stickerHotGroupId;
  els.stickerHotGroupFilter.textContent = "";
  const allOpt = document.createElement("option");
  allOpt.value = "";
  allOpt.textContent = "全部群";
  els.stickerHotGroupFilter.appendChild(allOpt);
  for (const grp of state.stickerHotAvailableGroups) {
    const opt = document.createElement("option");
    opt.value = grp.group_id;
    opt.textContent = grp.group_name
      ? `${grp.group_name} (${grp.group_id})`
      : grp.group_id;
    els.stickerHotGroupFilter.appendChild(opt);
  }
  const hasPrev = state.stickerHotAvailableGroups.some(
    (g) => g.group_id === prev
  );
  els.stickerHotGroupFilter.value = hasPrev ? prev : "";
}

function renderHotBanner() {
  if (!els.stickerHotBanner) return;
  const messages = [];
  if (state.stickerHotVisionEnabled === false) {
    messages.push("未开启识图，无法统计群聊表情热度");
  } else if (state.stickerHotPopularEnabled === false) {
    messages.push("自动收图已关闭，当前仅统计群聊热度");
  }
  if (messages.length === 0) {
    els.stickerHotBanner.textContent = "";
    els.stickerHotBanner.classList.add("hidden");
  } else {
    els.stickerHotBanner.textContent = messages.join(" · ");
    els.stickerHotBanner.classList.remove("hidden");
  }
}

function jumpToLibrarySticker(stickerId) {
  const sid = Number(stickerId);
  if (!Number.isSafeInteger(sid) || sid <= 0) return;
  setStickerSubTab("library");
  const focusCard = () => {
    const idx = state.stickers.findIndex((s) => Number(s.id) === sid);
    if (idx >= 0 && idx >= state.stickerRenderedCount) {
      while (state.stickerRenderedCount <= idx) {
        appendMoreStickers();
      }
    }
    const card = els.stickerGrid?.querySelector(
      `.sticker-card[data-sticker-id="${String(sid)}"]`
    );
    if (!card) return false;
    card.scrollIntoView({ behavior: "smooth", block: "center" });
    card.classList.add("is-highlight");
    window.setTimeout(() => {
      card.classList.remove("is-highlight");
    }, 2200);
    return true;
  };
  if (focusCard()) return;
  state.stickerCategory = "";
  state.stickerSource = "";
  state.stickerSearch = "";
  state.stickerIncludeDisabled = true;
  if (els.stickerCategoryFilter) els.stickerCategoryFilter.value = "";
  if (els.stickerSourceFilter) els.stickerSourceFilter.value = "";
  if (els.stickerSearchInput) els.stickerSearchInput.value = "";
  if (els.stickerIncludeDisabled) els.stickerIncludeDisabled.checked = true;
  void loadStickers().then(() => {
    focusCard();
  });
}

function buildHotStickerCard(item) {
  const card = document.createElement("article");
  card.className = "sticker-card sticker-hot-card";
  card.dataset.hotSha = item.sha256;

  const isReplay = Boolean(state.chatReplayRunId);
  const busy = state.stickerHotInflightShas.has(item.sha256);

  const thumbWrap = document.createElement("div");
  thumbWrap.className = "sticker-thumb-wrap";
  const fallback = document.createElement("div");
  fallback.className = "sticker-hot-placeholder";
  const fbTitle = document.createElement("span");
  fbTitle.textContent = "预览暂不可用";
  fallback.appendChild(fbTitle);
  const fallbackSummary = item.caption || item.ocr_text || "";
  if (fallbackSummary) {
    const fbDesc = document.createElement("span");
    fbDesc.textContent = fallbackSummary.slice(0, 48);
    fallback.appendChild(fbDesc);
  }

  const imgUrl = item.media_available
    ? item.preview_url
    : item.sticker_preview_url || "";
  if (imgUrl) {
    fallback.classList.add("hidden");
    const img = document.createElement("img");
    img.className = "sticker-thumb";
    img.loading = "lazy";
    img.alt = item.caption || item.ocr_text || item.sha256.slice(0, 8);
    bindHotMediaImageSrc(img, imgUrl, fallback);
    thumbWrap.append(img, fallback);
  } else {
    thumbWrap.appendChild(fallback);
  }

  const metricsRow = document.createElement("div");
  metricsRow.className = "sticker-hot-metrics";
  const seenPill = document.createElement("span");
  seenPill.className = "sticker-hot-metric-pill";
  seenPill.textContent = `出现 ${item.seen_count || 0} 次`;
  const spkPill = document.createElement("span");
  spkPill.className = "sticker-hot-metric-pill";
  spkPill.textContent = formatStickerHotSpeakerLabel(
    item.speaker_count,
    Boolean(item.speaker_capped)
  );
  const timeSpan = document.createElement("span");
  timeSpan.className = "sticker-hot-time";
  timeSpan.textContent = formatStickerHotRelativeTime(item.last_seen_at);
  metricsRow.append(seenPill, spkPill, timeSpan);

  card.append(thumbWrap, metricsRow);

  if (Array.isArray(item.groups) && item.groups.length > 0) {
    const grpRow = document.createElement("div");
    grpRow.className = "sticker-hot-groups";
    for (const grp of item.groups.slice(0, 4)) {
      const chip = document.createElement("span");
      chip.className = "sticker-chip";
      const label = grp.group_name || grp.group_id;
      chip.textContent = `${label} · ${grp.seen_count}次`;
      chip.title = `群 ${grp.group_id}`;
      grpRow.appendChild(chip);
    }
    if (item.groups.length > 4) {
      const moreChip = document.createElement("span");
      moreChip.className = "sticker-chip";
      moreChip.textContent = `+${item.groups.length - 4} 群`;
      grpRow.appendChild(moreChip);
    }
    card.appendChild(grpRow);
  }

  if (item.caption) {
    const desc = document.createElement("p");
    desc.className = "sticker-desc";
    desc.textContent = item.caption;
    desc.title = item.caption;
    card.appendChild(desc);
  }
  if (item.ocr_text) {
    const ocr = document.createElement("div");
    ocr.className = "sticker-ocr";
    ocr.textContent = `配字：${item.ocr_text}`;
    ocr.title = item.ocr_text;
    card.appendChild(ocr);
  }

  const foot = document.createElement("div");
  foot.className = "sticker-foot";
  const statusWrap = document.createElement("div");
  const actions = document.createElement("div");
  actions.className = "sticker-actions sticker-hot-actions";

  if (item.status === "collected") {
    const badge = document.createElement("span");
    badge.className = "sticker-hot-status-badge is-collected";
    badge.textContent = "已入库";
    statusWrap.appendChild(badge);
    if (item.sticker_id) {
      const viewBtn = document.createElement("button");
      viewBtn.type = "button";
      viewBtn.className = "btn btn-secondary btn-sm";
      viewBtn.textContent = "去库里查看";
      viewBtn.addEventListener("click", () => {
        jumpToLibrarySticker(item.sticker_id);
      });
      actions.appendChild(viewBtn);
    }
  } else if (item.status === "rejected") {
    const badge = document.createElement("span");
    badge.className = "sticker-hot-status-badge is-rejected";
    badge.textContent = `已拉黑（${formatStickerHotRejectReason(
      item.reject_reason,
      item.reject_expires_at
    )}）`;
    statusWrap.appendChild(badge);
    if (!isReplay) {
      const unrejBtn = document.createElement("button");
      unrejBtn.type = "button";
      unrejBtn.className = "btn btn-secondary btn-sm";
      unrejBtn.disabled = busy;
      unrejBtn.textContent = busy ? "处理中..." : "取消拉黑";
      unrejBtn.addEventListener("click", () => {
        void handleUnrejectHotSticker(item);
      });
      actions.appendChild(unrejBtn);
    }
  } else {
    const obsLabel = document.createElement("span");
    obsLabel.className = "sticker-use-count";
    obsLabel.textContent = "观察中";
    statusWrap.appendChild(obsLabel);
    if (!isReplay) {
      const collectBtn = document.createElement("button");
      collectBtn.type = "button";
      collectBtn.className = "btn btn-primary btn-sm";
      collectBtn.disabled = busy || !item.media_available;
      collectBtn.textContent = busy ? "收入中..." : "收入库";
      if (!item.media_available) {
        collectBtn.title = "原图缓存已过期，下次群里再出现会自动恢复";
      }
      collectBtn.addEventListener("click", () => {
        void handleCollectHotSticker(item);
      });

      const rejectBtn = document.createElement("button");
      rejectBtn.type = "button";
      rejectBtn.className = "btn btn-danger-ghost btn-sm";
      rejectBtn.disabled = busy;
      rejectBtn.textContent = "拉黑";
      rejectBtn.addEventListener("click", () => {
        void handleRejectHotSticker(item);
      });

      actions.append(collectBtn, rejectBtn);
    }
  }

  foot.append(statusWrap, actions);
  card.appendChild(foot);
  return card;
}

function replaceHotStickerCardInPlace(sha256) {
  if (!els.stickerHotGrid) return;
  const item = state.stickerHotItems.find((x) => x.sha256 === sha256);
  const existing = els.stickerHotGrid.querySelector(
    `.sticker-hot-card[data-hot-sha="${sha256}"]`
  );
  if (!item || !existing) {
    renderHotStickersView({ keepRenderedCount: true });
    return;
  }
  const nextCard = buildHotStickerCard(item);
  existing.replaceWith(nextCard);
}

function syncHotStickerLoadMoreDom() {
  const slice = computeHotStickerBatchSlice(
    state.stickerHotItems.length,
    state.stickerHotRenderedCount,
    STICKER_HOT_RENDER_BATCH_SIZE
  );
  if (els.stickerHotLoadMoreWrap) {
    els.stickerHotLoadMoreWrap.classList.toggle("hidden", !slice.hasMore);
  }
  if (els.btnStickerHotLoadMore && slice.hasMore) {
    els.btnStickerHotLoadMore.textContent = slice.buttonLabel;
  }
  if (!slice.hasMore && state.stickerHotLoadMoreObserver) {
    try {
      state.stickerHotLoadMoreObserver.disconnect();
    } catch {
      // ignore
    }
    state.stickerHotLoadMoreObserver = null;
  }
}

function appendMoreHotStickers() {
  if (!els.stickerHotGrid) return;
  const slice = computeHotStickerBatchSlice(
    state.stickerHotItems.length,
    state.stickerHotRenderedCount,
    STICKER_HOT_RENDER_BATCH_SIZE
  );
  if (!slice.hasMore) {
    syncHotStickerLoadMoreDom();
    return;
  }
  const frag = document.createDocumentFragment();
  for (let i = slice.current; i < slice.nextEnd; i += 1) {
    frag.appendChild(buildHotStickerCard(state.stickerHotItems[i]));
  }
  els.stickerHotGrid.appendChild(frag);
  state.stickerHotRenderedCount = slice.nextEnd;
  syncHotStickerLoadMoreDom();
}

function setupHotStickerLoadMoreObserver() {
  if (state.stickerHotLoadMoreObserver) {
    try {
      state.stickerHotLoadMoreObserver.disconnect();
    } catch {
      // ignore
    }
    state.stickerHotLoadMoreObserver = null;
  }
  if (
    typeof IntersectionObserver === "undefined" ||
    !els.stickerHotLoadMoreWrap ||
    state.stickerHotRenderedCount >= state.stickerHotItems.length
  ) {
    return;
  }
  const observer = new IntersectionObserver(
    (entries) => {
      if (state.activePage !== "stickers" || state.stickerActiveTab !== "hot") {
        return;
      }
      if (entries.some((e) => e.isIntersecting)) {
        appendMoreHotStickers();
      }
    },
    { rootMargin: "240px 0px" }
  );
  observer.observe(els.stickerHotLoadMoreWrap);
  state.stickerHotLoadMoreObserver = observer;
}

function renderHotStickersView({ keepRenderedCount = false } = {}) {
  renderHotGroupFilter();
  renderHotBanner();
  updateStickerCountBadge();
  if (els.stickerHotStatusPills) {
    for (const btn of els.stickerHotStatusPills.querySelectorAll(
      "[data-hot-status]"
    )) {
      btn.classList.toggle(
        "is-active",
        btn.dataset.hotStatus === state.stickerHotStatus
      );
    }
  }
  if (els.stickerHotSortSelect) {
    els.stickerHotSortSelect.value = state.stickerHotSort;
  }
  if (!els.stickerHotGrid) return;
  els.stickerHotGrid.textContent = "";
  const total = state.stickerHotItems.length;
  if (total === 0) {
    state.stickerHotRenderedCount = 0;
    const empty = document.createElement("div");
    empty.className = "empty-search";
    empty.textContent = "近 30 天暂无符合条件的群聊热门表情记录。";
    els.stickerHotGrid.appendChild(empty);
    syncHotStickerLoadMoreDom();
    return;
  }
  const targetCount = keepRenderedCount
    ? Math.min(total, Math.max(STICKER_HOT_RENDER_BATCH_SIZE, state.stickerHotRenderedCount))
    : Math.min(total, STICKER_HOT_RENDER_BATCH_SIZE);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < targetCount; i += 1) {
    frag.appendChild(buildHotStickerCard(state.stickerHotItems[i]));
  }
  els.stickerHotGrid.appendChild(frag);
  state.stickerHotRenderedCount = targetCount;
  syncHotStickerLoadMoreDom();
  setupHotStickerLoadMoreObserver();
}

async function loadHotStickers({ silent = false } = {}) {
  const reqSeq = ++state.stickerHotReqSeq;
  state.stickerHotLoading = true;
  if (!state.stickerHotLoaded && els.stickerHotGrid && !silent) {
    els.stickerHotGrid.textContent = "";
    const loading = document.createElement("div");
    loading.className = "loading-state";
    loading.textContent = "正在加载群聊热门表情...";
    els.stickerHotGrid.appendChild(loading);
  }
  const params = new URLSearchParams();
  if (state.stickerHotGroupId) params.set("group_id", state.stickerHotGroupId);
  if (state.stickerHotStatus) params.set("status", state.stickerHotStatus);
  if (state.stickerHotSort) params.set("sort", state.stickerHotSort);
  params.set("limit", "100");
  appendReplayRunIdParam(params);
  try {
    const res = await apiFetch(`/api/stickers/hot?${params.toString()}`);
    if (reqSeq !== state.stickerHotReqSeq) return false;
    if (res.status === 401) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return false;
    }
    if (!res.ok || !res.data) {
      if (!silent) {
        showToast(res.data?.detail || "加载群聊热门榜失败。", "danger");
      }
      return false;
    }
    state.stickerHotItems = Array.isArray(res.data.items) ? res.data.items : [];
    state.stickerHotTotalCount = Number(res.data.total_count) || 0;
    if (
      state.stickerHotStatus === "all" &&
      !state.stickerHotGroupId
    ) {
      state.stickerHotObsCount = state.stickerHotTotalCount;
    }
    state.stickerHotAvailableGroups = Array.isArray(res.data.available_groups)
      ? res.data.available_groups
      : [];
    if (typeof res.data.popular_enabled === "boolean") {
      state.stickerHotPopularEnabled = res.data.popular_enabled;
    }
    if (typeof res.data.vision_enabled === "boolean") {
      state.stickerHotVisionEnabled = res.data.vision_enabled;
    }
    state.stickerHotLoaded = true;
    renderHotStickersView();
    return true;
  } catch (err) {
    if (reqSeq !== state.stickerHotReqSeq) return false;
    if (!silent) {
      showToast(
        `加载群聊热门榜失败：${err instanceof Error ? err.message : String(err)}`,
        "danger"
      );
    }
    return false;
  } finally {
    if (reqSeq === state.stickerHotReqSeq) {
      state.stickerHotLoading = false;
    }
  }
}

async function handleCollectHotSticker(item) {
  const sha = item.sha256;
  if (!sha || state.stickerHotInflightShas.has(sha)) return;
  state.stickerHotInflightShas.add(sha);
  replaceHotStickerCardInPlace(sha);
  try {
    const body = {};
    if (state.stickerHotGroupId) {
      body.group_id = state.stickerHotGroupId;
    } else if (Array.isArray(item.groups) && item.groups.length > 0) {
      body.group_id = item.groups[0].group_id;
    }
    const res = await apiFetch(
      `/api/stickers/hot/${encodeURIComponent(sha)}/collect`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }
    );
    if (res.status === 401) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return;
    }
    if (!res.ok || !res.data?.ok) {
      showToast(res.data?.detail || "收入表情包库失败。", "danger");
      return;
    }
    const sticker = res.data.sticker || null;
    if (sticker && sticker.id) {
      item.status = "collected";
      item.sticker_id = sticker.id;
      item.sticker_preview_url = `/api/stickers/${sticker.id}/image?preview=1`;
      item.reject_reason = "";
      item.reject_expires_at = 0;
    } else if (res.data.status === "already_exists") {
      item.reject_reason = "";
      item.reject_expires_at = 0;
    }
    if (Array.isArray(res.data.categories)) {
      state.stickerCategories = res.data.categories;
    }
    showToast(
      res.data.status === "already_exists"
        ? sticker && sticker.id
          ? "该表情包已在图库中。"
          : "图库中已存在相似表情包。"
        : "已收入表情包库。",
      "success"
    );
    void loadStickers({ silent: true });
  } catch (err) {
    showToast(
      `收入表情包库失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.stickerHotInflightShas.delete(sha);
    replaceHotStickerCardInPlace(sha);
  }
}

async function handleRejectHotSticker(item) {
  const sha = item.sha256;
  if (!sha || state.stickerHotInflightShas.has(sha)) return;
  state.stickerHotInflightShas.add(sha);
  replaceHotStickerCardInPlace(sha);
  try {
    const res = await apiFetch(
      `/api/stickers/hot/${encodeURIComponent(sha)}/reject`,
      { method: "POST" }
    );
    if (res.status === 401) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return;
    }
    if (!res.ok || !res.data?.ok) {
      showToast(res.data?.detail || "拉黑失败。", "danger");
      return;
    }
    item.status = "rejected";
    item.reject_reason = res.data.reject_reason || "manual_blacklist";
    item.reject_expires_at = Number(res.data.reject_expires_at) || 0;
    showToast("已永久拉黑，后续不再自动收藏。", "success");
  } catch (err) {
    showToast(
      `拉黑失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.stickerHotInflightShas.delete(sha);
    replaceHotStickerCardInPlace(sha);
  }
}

async function handleUnrejectHotSticker(item) {
  const sha = item.sha256;
  if (!sha || state.stickerHotInflightShas.has(sha)) return;
  state.stickerHotInflightShas.add(sha);
  replaceHotStickerCardInPlace(sha);
  try {
    const res = await apiFetch(
      `/api/stickers/rejected/${encodeURIComponent(sha)}`,
      { method: "DELETE" }
    );
    if (res.status === 401) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return;
    }
    if (!res.ok || !res.data?.ok) {
      showToast(res.data?.detail || "取消拉黑失败。", "danger");
      return;
    }
    item.status = item.sticker_id ? "collected" : "observing";
    item.reject_reason = "";
    item.reject_expires_at = 0;
    showToast("已取消拉黑。", "success");
  } catch (err) {
    showToast(
      `取消拉黑失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.stickerHotInflightShas.delete(sha);
    replaceHotStickerCardInPlace(sha);
  }
}

function setStickerSubTab(tab) {
  const nextTab = tab === "hot" ? "hot" : "library";
  state.stickerActiveTab = nextTab;
  const isHot = nextTab === "hot";
  if (els.btnStickerTabLibrary) {
    els.btnStickerTabLibrary.classList.toggle("is-active", !isHot);
    els.btnStickerTabLibrary.setAttribute("aria-selected", isHot ? "false" : "true");
  }
  if (els.btnStickerTabHot) {
    els.btnStickerTabHot.classList.toggle("is-active", isHot);
    els.btnStickerTabHot.setAttribute("aria-selected", isHot ? "true" : "false");
  }
  if (els.stickerLibraryPanel) {
    els.stickerLibraryPanel.classList.toggle("hidden", isHot);
  }
  if (els.stickerHotPanel) {
    els.stickerHotPanel.classList.toggle("hidden", !isHot);
  }
  if (isHot) {
    void loadHotStickers();
  }
}

function openStickerModal(sticker) {
  if (!els.stickerModal) return;
  const sid = Number(sticker?.id);
  if (!Number.isSafeInteger(sid) || sid <= 0) {
    showToast("无效的表情包 ID，无法编辑。", "danger");
    return;
  }
  const origTagsText = (sticker.emotion_tags || []).join("、");
  const origScenariosText = (sticker.usage_scenarios || []).join("、");
  state.stickerModal = {
    id: sid,
    saving: false,
    origSnapshot: {
      description: String(sticker.description || "").trim(),
      category: String(sticker.category || "").trim(),
      ocr_text: String(sticker.ocr_text || "").trim(),
      emotion_tags: Array.isArray(sticker.emotion_tags)
        ? sticker.emotion_tags.slice()
        : [],
      usage_scenarios: Array.isArray(sticker.usage_scenarios)
        ? sticker.usage_scenarios.slice()
        : [],
      origTagsText,
      origScenariosText,
      aiFilledTags: null,
      aiFilledTagsText: "",
      aiFilledScenarios: null,
      aiFilledScenariosText: "",
      enabled: Boolean(sticker.enabled),
      revision: String(sticker.revision || "").trim(),
    },
  };
  els.stickerModalTitle.textContent = `编辑表情包 #${sticker.id}`;
  bindStickerImageSrc(els.stickerModalPreview, sticker.id, {
    preview: true,
    imageV: sticker.image_v || "",
  });
  els.stickerFieldDesc.value = sticker.description || "";
  els.stickerFieldCategory.value = sticker.category || "";
  els.stickerFieldOcr.value = sticker.ocr_text || "";
  els.stickerFieldTags.value = origTagsText;
  els.stickerFieldScenarios.value = origScenariosText;
  els.stickerFieldEnabled.checked = Boolean(sticker.enabled);
  els.stickerModalSave.disabled = false;
  els.stickerModalSave.textContent = "保存并重算向量";
  setStickerModalError("");
  els.stickerModal.classList.remove("hidden");
  els.stickerFieldDesc.focus();
}

function closeStickerModal({ force = false } = {}) {
  if (!els.stickerModal) return;
  if (state.stickerModal?.saving && !force) {
    showToast("正在保存修改，请等待保存完成后再关闭。", "warning");
    return;
  }
  els.stickerModal.classList.add("hidden");
  if (els.stickerModalPreview) {
    els.stickerModalPreview.removeAttribute("src");
    els.stickerModalPreview.dataset.stickerCacheKey = "";
    els.stickerModalPreview.dataset.stickerId = "";
  }
  state.stickerModal = null;
}

async function handleSaveSticker() {
  if (!state.stickerModal || state.stickerModal.saving) return;
  const { id, origSnapshot } = state.stickerModal;
  if (!Number.isSafeInteger(id) || id <= 0) {
    setStickerModalError("无效的表情包 ID，无法保存。");
    return;
  }
  if (state.stickerInflightIds.has(id)) return;

  const { payload, hasChanges } = buildSingleStickerUpdatePayload(origSnapshot, {
    description: els.stickerFieldDesc.value.trim(),
    category: els.stickerFieldCategory.value.trim(),
    ocr_text: els.stickerFieldOcr.value.trim(),
    emotion_tags: splitStickerTags(els.stickerFieldTags.value),
    emotion_tags_text: els.stickerFieldTags.value,
    usage_scenarios: splitStickerTags(els.stickerFieldScenarios.value),
    usage_scenarios_text: els.stickerFieldScenarios.value,
    enabled: els.stickerFieldEnabled.checked,
  });
  if (!hasChanges) {
    closeStickerModal();
    showToast("未检测到修改。", "info");
    return;
  }

  state.stickerInflightIds.add(id);
  state.stickerModal.saving = true;
  els.stickerModalSave.disabled = true;
  els.stickerModalSave.textContent = "保存中...";
  setStickerModalError("");
  invalidateStickerLoads();

  let needsCategoryReload = false;
  try {
    const res = await apiFetch(`/api/stickers/${encodeURIComponent(String(id))}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    });
    invalidateStickerLoads();
    if (res.status === 401) {
      openAuthModal("访问令牌无效，请重新输入。");
      return;
    }
    if (res.status === 409) {
      if (res.data?.sticker && typeof res.data.sticker.id === "number") {
        _applyUpdatedStickersToGrid([res.data.sticker], null);
      }
      setStickerModalError(
        res.data?.detail || "该表情包在编辑期间已被其他操作修改，请刷新后重试。"
      );
      return;
    }
    if (!res.ok) {
      setStickerModalError(res.data?.detail || "保存表情包信息失败。");
      return;
    }
    closeStickerModal({ force: true });
    const updated = res.data?.sticker;
    if (updated && typeof updated.id === "number") {
      const stillMatches = matchesStickerFilter(
        updated,
        getStickerFilterSnapshot()
      );
      const existingCard = els.stickerGrid?.querySelector(
        `.sticker-card[data-sticker-id="${String(updated.id)}"]`
      );
      if (stillMatches) {
        const idx = state.stickers.findIndex((s) => s.id === updated.id);
        if (idx >= 0) {
          state.stickers[idx] = updated;
        }
        if (existingCard && typeof existingCard.replaceWith === "function") {
          existingCard.replaceWith(
            buildStickerCard(updated, {
              imageSignal: state.stickerImageAbortController?.signal || null,
            })
          );
        }
      } else {
        state.stickers = state.stickers.filter((s) => s.id !== updated.id);
        state.stickerSelectedIds.delete(updated.id);
        if (existingCard) {
          existingCard.remove();
          state.stickerRenderedCount = Math.max(0, state.stickerRenderedCount - 1);
        }
        if (state.stickers.length === 0) {
          renderStickersView();
        } else if (state.stickerRenderedCount === 0) {
          appendMoreStickers();
        }
        syncStickerBatchBarDom();
        syncStickerLoadMoreDom();
      }
      needsCategoryReload = applyStickerCategoriesFromResponse(
        res.data?.categories
      );
      updateStickerCountBadge();
    } else {
      needsCategoryReload = true;
    }
    if (res.data?.embedding_pending) {
      showToast("已保存元数据，向量待补算。", "warning", 5000);
    } else {
      showToast("已保存描述并重算向量", "success");
    }
  } catch (err) {
    invalidateStickerLoads();
    setStickerModalError(
      `保存时发生网络错误：${err instanceof Error ? err.message : String(err)}`
    );
  } finally {
    state.stickerInflightIds.delete(id);
    if (state.stickerModal) state.stickerModal.saving = false;
    els.stickerModalSave.disabled = false;
    els.stickerModalSave.textContent = "保存并重算向量";
  }
  if (needsCategoryReload && state.activePage === "stickers") {
    void loadStickers({ silent: true });
  }
}

async function handleToggleStickerPinned(sticker) {
  if (state.stickerInflightIds.has(sticker.id)) return;
  state.stickerInflightIds.add(sticker.id);
  invalidateStickerLoads();

  const prevPinned = Boolean(sticker.pinned);
  const nextPinned = !prevPinned;
  const applyPinDom = (val, serverRecord = null) => {
    const merged = serverRecord
      ? { ...sticker, ...serverRecord, pinned: Boolean(serverRecord.pinned) }
      : { ...sticker, pinned: val };
    sticker.pinned = Boolean(merged.pinned);
    if (serverRecord && typeof serverRecord.updated_at !== "undefined") {
      sticker.updated_at = serverRecord.updated_at;
    }
    const idx = state.stickers.findIndex((s) => s.id === sticker.id);
    if (idx >= 0) {
      state.stickers[idx] = { ...state.stickers[idx], ...merged };
    }
    const card = els.stickerGrid?.querySelector(
      `.sticker-card[data-sticker-id="${String(sticker.id)}"]`
    );
    if (card) {
      card.classList.toggle("is-pinned", Boolean(merged.pinned));
      const pinBtn = card.querySelector('[data-sticker-action="pin"]');
      if (pinBtn) {
        pinBtn.classList.toggle("is-pinned", Boolean(merged.pinned));
        pinBtn.setAttribute("aria-pressed", merged.pinned ? "true" : "false");
        pinBtn.textContent = merged.pinned ? "已锁定" : "锁定";
      }
    }
  };

  applyPinDom(nextPinned);
  try {
    const res = await apiFetch(
      `/api/stickers/${encodeURIComponent(String(sticker.id))}/pin`,
      {
        method: "POST",
        body: JSON.stringify({ pinned: nextPinned }),
      }
    );
    invalidateStickerLoads();
    if (res.status === 401) {
      applyPinDom(prevPinned);
      openAuthModal("需要身份验证。");
      return;
    }
    if (!res.ok || !res.data?.sticker) {
      applyPinDom(prevPinned);
      showToast(res.data?.detail || "切换锁定状态失败。", "danger");
      return;
    }
    applyPinDom(Boolean(res.data.sticker.pinned), res.data.sticker);
    showToast(nextPinned ? "已锁定，免受自动淘汰。" : "已取消锁定。", "success");
  } catch (err) {
    invalidateStickerLoads();
    applyPinDom(prevPinned);
    showToast(
      `切换锁定失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.stickerInflightIds.delete(sticker.id);
  }
}

async function handleToggleStickerEnabled(sticker) {
  if (state.stickerInflightIds.has(sticker.id)) return;
  state.stickerInflightIds.add(sticker.id);
  invalidateStickerLoads();

  const prevEnabled = Boolean(sticker.enabled);
  const nextEnabled = !prevEnabled;
  const origIndex = state.stickers.findIndex((s) => s.id === sticker.id);
  const wasSelected = state.stickerSelectedIds.has(sticker.id);
  const willHide = !state.stickerIncludeDisabled && !nextEnabled;

  // Optimistic in-place update
  sticker.enabled = nextEnabled;
  const card = els.stickerGrid?.querySelector(
    `.sticker-card[data-sticker-id="${String(sticker.id)}"]`
  );
  if (willHide) {
    state.stickers = state.stickers.filter((s) => s.id !== sticker.id);
    state.stickerSelectedIds.delete(sticker.id);
    if (card) {
      card.remove();
      state.stickerRenderedCount = Math.max(0, state.stickerRenderedCount - 1);
    }
    if (state.stickers.length === 0) {
      renderStickersView();
    } else if (state.stickerRenderedCount === 0) {
      appendMoreStickers();
    }
  } else if (card) {
    card.classList.toggle("is-disabled", !nextEnabled);
    const toggleBtn = card.querySelector('[data-sticker-action="toggle"]');
    if (toggleBtn) toggleBtn.textContent = nextEnabled ? "禁用" : "启用";
  }
  updateStickerCountBadge();
  syncStickerBatchBarDom();
  syncStickerLoadMoreDom();

  const rollback = () => {
    sticker.enabled = prevEnabled;
    if (willHide) {
      state.stickers = applyLocalizedStickerRollback(
        state.stickers,
        sticker,
        origIndex
      );
      if (wasSelected && state.stickerBatchMode) {
        state.stickerSelectedIds.add(sticker.id);
      }
      renderStickersView({ keepRenderedCount: true });
      return;
    }
    const idx = state.stickers.findIndex((s) => s.id === sticker.id);
    if (idx >= 0) {
      state.stickers[idx] = { ...state.stickers[idx], enabled: prevEnabled };
    }
    const curCard = els.stickerGrid?.querySelector(
      `.sticker-card[data-sticker-id="${String(sticker.id)}"]`
    );
    if (curCard) {
      curCard.classList.toggle("is-disabled", !prevEnabled);
      const toggleBtn = curCard.querySelector('[data-sticker-action="toggle"]');
      if (toggleBtn) toggleBtn.textContent = prevEnabled ? "禁用" : "启用";
      updateStickerCountBadge();
      syncStickerBatchBarDom();
    } else {
      renderStickersView({ keepRenderedCount: true });
    }
  };

  let needsCategoryReload = false;
  try {
    const res = await apiFetch(
      `/api/stickers/${encodeURIComponent(String(sticker.id))}`,
      {
        method: "PUT",
        body: JSON.stringify({ enabled: nextEnabled }),
      }
    );
    invalidateStickerLoads();
    if (res.status === 401) {
      rollback();
      openAuthModal("需要身份验证。");
      return;
    }
    if (!res.ok) {
      rollback();
      showToast(res.data?.detail || "更新表情包状态失败。", "danger");
      return;
    }
    if (res.data?.sticker) {
      const idx = state.stickers.findIndex((s) => s.id === sticker.id);
      if (idx >= 0) state.stickers[idx] = res.data.sticker;
    }
    needsCategoryReload = applyStickerCategoriesFromResponse(
      res.data?.categories
    );
    updateStickerCountBadge();
    showToast(nextEnabled ? "已启用该表情包。" : "已禁用该表情包。", "info");
  } catch (err) {
    invalidateStickerLoads();
    rollback();
    showToast(
      `更新表情包状态失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.stickerInflightIds.delete(sticker.id);
  }
  if (needsCategoryReload && state.activePage === "stickers") {
    void loadStickers({ silent: true });
  }
}

async function handleDeleteSticker(sticker) {
  if (state.stickerInflightIds.has(sticker.id)) return;
  if (!window.confirm(`确定要删除表情包 #${sticker.id} 吗？此操作不可撤销。`)) {
    return;
  }
  state.stickerInflightIds.add(sticker.id);
  invalidateStickerLoads();

  const origIndex = state.stickers.findIndex((s) => s.id === sticker.id);
  const wasSelected = state.stickerSelectedIds.has(sticker.id);

  // Optimistic removal from state & DOM (no full list reload!)
  state.stickers = state.stickers.filter((s) => s.id !== sticker.id);
  state.stickerSelectedIds.delete(sticker.id);
  const card = els.stickerGrid?.querySelector(
    `.sticker-card[data-sticker-id="${String(sticker.id)}"]`
  );
  if (card) {
    card.remove();
    state.stickerRenderedCount = Math.max(0, state.stickerRenderedCount - 1);
  }
  if (state.stickers.length === 0) {
    renderStickersView();
  } else {
    if (state.stickerRenderedCount === 0) {
      appendMoreStickers();
    }
    updateStickerCountBadge();
    syncStickerBatchBarDom();
    syncStickerLoadMoreDom();
  }

  const rollback = () => {
    state.stickers = applyLocalizedStickerRollback(
      state.stickers,
      sticker,
      origIndex
    );
    if (wasSelected && state.stickerBatchMode) {
      state.stickerSelectedIds.add(sticker.id);
    }
    renderStickersView({ keepRenderedCount: true });
  };

  let needsCategoryReload = false;
  try {
    const res = await apiFetch(
      `/api/stickers/${encodeURIComponent(String(sticker.id))}`,
      { method: "DELETE" }
    );
    invalidateStickerLoads();
    if (res.status === 401) {
      rollback();
      openAuthModal("需要身份验证。");
      return;
    }
    if (!res.ok) {
      rollback();
      showToast(res.data?.detail || "删除表情包失败。", "danger");
      return;
    }
    revokeStickerImageCacheById(sticker.id);
    needsCategoryReload = applyStickerCategoriesFromResponse(
      res.data?.categories
    );
    showToast(`已删除表情包 #${sticker.id}。`, "success");
  } catch (err) {
    invalidateStickerLoads();
    rollback();
    showToast(
      `删除表情包失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.stickerInflightIds.delete(sticker.id);
  }
  if (needsCategoryReload && state.activePage === "stickers") {
    void loadStickers({ silent: true });
  }
}

async function handleBatchUpdateStickers({
  pinned = null,
  enabled = null,
  label = "批量更新",
} = {}) {
  const ids = Array.from(state.stickerSelectedIds).filter(
    (id) => !state.stickerInflightIds.has(id)
  );
  if (ids.length === 0) return;
  if (pinned === null && enabled === null) return;

  for (const id of ids) state.stickerInflightIds.add(id);
  invalidateStickerLoads();

  let totalUpdated = 0;
  let lastCategories = null;
  const allUpdatedStickers = [];
  try {
    for (let i = 0; i < ids.length; i += STICKER_BATCH_DELETE_CHUNK_SIZE) {
      const chunk = ids.slice(i, i + STICKER_BATCH_DELETE_CHUNK_SIZE);
      const body = { ids: chunk };
      if (pinned !== null) body.pinned = Boolean(pinned);
      if (enabled !== null) body.enabled = Boolean(enabled);
      const res = await apiFetch("/api/stickers/batch-update", {
        method: "POST",
        body: JSON.stringify(body),
      });
      invalidateStickerLoads();
      if (res.status === 401) {
        openAuthModal("需要身份验证。");
        return;
      }
      if (!res.ok) {
        showToast(
          res.data?.detail || `${label}失败。`,
          "danger"
        );
        return;
      }
      totalUpdated += Number(res.data?.updated_count || 0);
      if (Array.isArray(res.data?.stickers)) {
        allUpdatedStickers.push(...res.data.stickers);
      }
      if (Array.isArray(res.data?.categories)) {
        lastCategories = res.data.categories;
      }
    }
    if (allUpdatedStickers.length > 0 || Array.isArray(lastCategories)) {
      _applyUpdatedStickersToGrid(allUpdatedStickers, lastCategories);
    }
    showToast(`已${label} ${totalUpdated} 张表情包。`, "success");
  } finally {
    for (const id of ids) state.stickerInflightIds.delete(id);
  }
}

async function handleBatchDeleteStickers() {
  const ids = Array.from(state.stickerSelectedIds).filter(
    (id) => !state.stickerInflightIds.has(id)
  );
  if (ids.length === 0) return;
  if (
    !window.confirm(
      `确定要批量删除已选的 ${ids.length} 张表情包吗？此操作不可撤销。`
    )
  ) {
    return;
  }

  for (const id of ids) state.stickerInflightIds.add(id);
  invalidateStickerLoads();

  const wasBatchMode = state.stickerBatchMode;
  const idSet = new Set(ids);
  const removedEntries = [];
  state.stickers.forEach((s, idx) => {
    if (idSet.has(s.id)) {
      removedEntries.push({ sticker: s, origIndex: idx });
    }
  });

  // Optimistic batch removal (defer exiting batch mode until server confirms)
  state.stickers = state.stickers.filter((s) => !idSet.has(s.id));
  for (const id of ids) state.stickerSelectedIds.delete(id);
  if (els.stickerGrid) {
    for (const id of ids) {
      const card = els.stickerGrid.querySelector(
        `.sticker-card[data-sticker-id="${String(id)}"]`
      );
      if (card) {
        card.remove();
        state.stickerRenderedCount = Math.max(0, state.stickerRenderedCount - 1);
      }
    }
  }
  if (state.stickers.length === 0) {
    renderStickersView();
  } else {
    if (state.stickerRenderedCount === 0) {
      appendMoreStickers();
    }
    updateStickerCountBadge();
    syncStickerBatchBarDom();
    syncStickerLoadMoreDom();
  }

  const deletedIdsSet = new Set();
  const rollbackRemaining = () => {
    state.stickers = applyLocalizedBatchRollback(
      state.stickers,
      removedEntries,
      deletedIdsSet
    );
    if (wasBatchMode) {
      state.stickerBatchMode = true;
      for (const entry of removedEntries) {
        if (!deletedIdsSet.has(entry.sticker.id)) {
          state.stickerSelectedIds.add(entry.sticker.id);
        }
      }
    }
    renderStickersView({ keepRenderedCount: true });
  };

  let lastCategories = null;
  let needsCategoryReload = false;
  try {
    for (let i = 0; i < ids.length; i += STICKER_BATCH_DELETE_CHUNK_SIZE) {
      const chunk = ids.slice(i, i + STICKER_BATCH_DELETE_CHUNK_SIZE);
      const res = await apiFetch("/api/stickers/batch-delete", {
        method: "POST",
        body: JSON.stringify({ ids: chunk }),
      });
      invalidateStickerLoads();
      if (res.status === 401) {
        rollbackRemaining();
        openAuthModal("需要身份验证。");
        return;
      }
      if (!res.ok) {
        rollbackRemaining();
        const partialNote =
          deletedIdsSet.size > 0
            ? `（此前已删除 ${deletedIdsSet.size} 张，剩余项已恢复）`
            : "";
        showToast(
          `${res.data?.detail || "批量删除表情包失败。"}${partialNote}`,
          "danger"
        );
        return;
      }
      if (Array.isArray(res.data?.categories)) {
        lastCategories = res.data.categories;
      }
      const chunkDeleted = Array.isArray(res.data?.deleted_ids)
        ? res.data.deleted_ids
        : chunk;
      for (const did of chunkDeleted) {
        deletedIdsSet.add(did);
        revokeStickerImageCacheById(did);
      }
    }
    needsCategoryReload = applyStickerCategoriesFromResponse(lastCategories);
    if (state.stickers.length === 0 && state.stickerBatchMode) {
      setStickerBatchMode(false);
    }
    showToast(`已批量删除 ${deletedIdsSet.size} 张表情包。`, "success");
  } catch (err) {
    invalidateStickerLoads();
    rollbackRemaining();
    showToast(
      `批量删除表情包失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    for (const id of ids) state.stickerInflightIds.delete(id);
  }
  if (needsCategoryReload && state.activePage === "stickers") {
    void loadStickers({ silent: true });
  }
}

async function handleImportStickerPack() {
  const packDir = els.stickerPackDir?.value.trim() || "";
  if (!packDir) {
    showToast("请先输入表情包目录路径。", "warning");
    els.stickerPackDir?.focus();
    return;
  }
  els.btnStickerImport.disabled = true;
  try {
    const res = await apiFetch("/api/stickers/import-pack", {
      method: "POST",
      body: JSON.stringify({ pack_dir: packDir, trusted: true }),
    });
    if (res.status === 401) {
      openAuthModal("需要身份验证。");
      return;
    }
    if (!res.ok) {
      showToast(res.data?.detail || "启动导入任务失败。", "danger");
      return;
    }
    state.stickerImportJob = res.data?.import_job || null;
    state.stickerWasImporting = true;
    renderStickerImportJob();
    scheduleStickerPolling();
    showToast("已开始后台导入并识图向量化。", "info");
  } finally {
    if (!state.stickerImportJob?.running) {
      els.btnStickerImport.disabled = false;
    }
  }
}

async function handleSyncQqStickers() {
  els.btnStickerSyncQq.disabled = true;
  els.btnStickerSyncQq.textContent = "同步中...";
  try {
    const res = await apiFetch("/api/stickers/sync-qq", { method: "POST" });
    if (res.status === 401) {
      openAuthModal("需要身份验证。");
      return;
    }
    if (!res.ok) {
      showToast(res.data?.detail || "同步 QQ 收藏夹失败。", "danger", 5200);
      return;
    }
    const r = res.data?.result || {};
    await loadStickers({ silent: true });
    showToast(
      `QQ 收藏同步完成：共 ${r.total || 0} 张，新增 ${r.added || 0}，跳过 ${r.skipped || 0}，失败 ${r.failed || 0}。`,
      "success",
      5200
    );
  } finally {
    els.btnStickerSyncQq.disabled = false;
    els.btnStickerSyncQq.textContent = "同步 QQ 收藏";
  }
}

/* ---------- Actions ---------- */

async function loadMeta() {
  const res = await apiFetch("/api/meta");
  if (!res.ok || !res.data) {
    throw new Error("无法加载服务元信息。");
  }
  state.meta = res.data;
  const isUnauthenticated = res.data.authenticated === false;
  els.metaVersion.textContent = res.data.version ? `v${res.data.version}` : "v--";
  const cfgPath = typeof res.data.config_path === "string" ? res.data.config_path : "";
  const cfgBasename = cfgPath
    ? cfgPath.split(/[\\/]/).filter(Boolean).pop() || cfgPath
    : "";
  els.metaConfigPath.textContent =
    cfgBasename || (isUnauthenticated ? "需登录查看" : "config.json");
  els.metaConfigPath.title = cfgPath || "配置文件路径";

  els.metaStatus.classList.remove("running", "standalone");
  if (isUnauthenticated) {
    els.metaStatus.classList.add("standalone");
    els.metaStatusText.textContent = "等待验证";
  } else if (res.data.bot_running) {
    els.metaStatus.classList.add("running");
    els.metaStatusText.textContent = "随 Bot 运行";
  } else {
    els.metaStatus.classList.add("standalone");
    els.metaStatusText.textContent = "独立 WebUI";
  }

  els.btnAuth.classList.toggle("hidden", !res.data.auth_required);
}

async function loadSchemaAndConfig() {
  const [schemaRes, defaultsRes, configRes] = await Promise.all([
    apiFetch("/api/config/schema", { cache: "no-cache" }),
    apiFetch("/api/config/defaults", { cache: "no-cache" }),
    apiFetch("/api/config"),
  ]);

  if (
    schemaRes.status === 401 ||
    defaultsRes.status === 401 ||
    configRes.status === 401
  ) {
    openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
    return false;
  }
  if (!schemaRes.ok || !schemaRes.data) {
    showToast("加载配置结构（Schema）失败。", "danger");
    return false;
  }

  state.schema = schemaRes.data;
  state.defaultsConfig =
    defaultsRes.ok && defaultsRes.data ? deepClone(defaultsRes.data) : null;
  const sectionKeys = Object.keys(state.schema.properties || {});
  if (!state.activeSection || !sectionKeys.includes(state.activeSection)) {
    state.activeSection = getDefaultSettingsSection(state.schema);
  }

  if (configRes.status === 422 && configRes.data) {
    // Existing file on disk is corrupted or fails schema validation.
    clearLocalWidgetState();
    state.configExists = true;
    state.corruptedRecovery = {
      detail: configRes.data.detail || "配置文件无效。",
      errors: configRes.data.errors || [],
    };
    setValidationErrors(configRes.data.errors || []);
    if (configRes.data.raw_config && typeof configRes.data.raw_config === "object") {
      state.draftConfig = deepClone(configRes.data.raw_config);
      state.savedConfig = null;
    } else {
      state.draftConfig = state.defaultsConfig ? deepClone(state.defaultsConfig) : {};
      state.savedConfig = null;
    }
    els.rawEditor.value =
      typeof configRes.data.raw_text === "string" && configRes.data.raw_text !== ""
        ? configRes.data.raw_text
        : JSON.stringify(state.draftConfig, null, 2);
    state.settingsSubMode = "raw";
    state.activePage = "settings";
    syncPageHash("settings", { replace: true });
    applyPageDom();
    const errSummary = formatRawErrorsSummary(configRes.data.errors || []);
    setRawError(errSummary || state.corruptedRecovery.detail);
  } else if (configRes.ok && configRes.data) {
    clearLocalWidgetState();
    state.corruptedRecovery = null;
    state.configExists = Boolean(configRes.data.exists);
    state.savedConfig = deepClone(configRes.data.config);
    state.draftConfig = deepClone(configRes.data.config);
    syncDryRunState(
      Boolean(state.savedConfig?.napcat?.dry_run),
      Array.isArray(state.savedConfig?.napcat?.dry_run_groups)
        ? state.savedConfig.napcat.dry_run_groups
        : [],
      state.savedConfig?.napcat?.dry_run_overrides
    );
    setValidationErrors([]);
    els.rawEditor.value = JSON.stringify(state.draftConfig, null, 2);
    setRawError("");
  } else {
    showToast(configRes.data?.detail || "加载配置文件失败。", "danger");
    return false;
  }

  state.schemaConfigLoaded = true;
  recomputeDirty();
  renderBanners();
  renderSidebar();
  renderForm();
  return true;
}

function renderSettingsLoadError(message) {
  if (!els.formRoot) return;
  els.formRoot.textContent = "";
  const box = document.createElement("div");
  box.className = "banner banner-danger";
  const text = document.createElement("span");
  text.textContent = message;
  box.appendChild(text);
  const retryBtn = document.createElement("button");
  retryBtn.type = "button";
  retryBtn.className = "btn btn-secondary btn-sm";
  retryBtn.textContent = "重试加载";
  retryBtn.addEventListener("click", () => {
    void ensureSchemaAndConfigLoaded({ force: true });
  });
  box.appendChild(retryBtn);
  els.formRoot.appendChild(box);
}

async function ensureSchemaAndConfigLoaded({ force = false } = {}) {
  if (
    !force &&
    state.schemaConfigLoaded &&
    state.schema &&
    (state.draftConfig || state.corruptedRecovery)
  ) {
    return true;
  }
  if (!force && state.schemaConfigPromise) {
    return state.schemaConfigPromise;
  }
  if (els.formRoot && (!state.schema || !state.draftConfig)) {
    els.formRoot.textContent = "";
    const loading = document.createElement("div");
    loading.className = "loading-state";
    loading.textContent = "正在加载配置结构与配置文件...";
    els.formRoot.appendChild(loading);
  }
  const promise = (async () => {
    let errDetail = "";
    let ok = false;
    try {
      ok = Boolean(await loadSchemaAndConfig());
    } catch (err) {
      errDetail = err instanceof Error ? err.message : String(err);
      showToast(`加载配置失败：${errDetail}`, "danger");
      ok = false;
    }
    if (!ok && !state.schema) {
      renderSettingsLoadError(
        errDetail
          ? `加载配置失败：${errDetail}`
          : "加载配置结构或配置文件失败，请检查登录状态或点击重试。"
      );
    }
    return ok;
  })().finally(() => {
    if (state.schemaConfigPromise === promise) {
      state.schemaConfigPromise = null;
    }
  });
  state.schemaConfigPromise = promise;
  return promise;
}

async function handleLoadDefaults() {
  if (!state.schema) {
    const loaded = await ensureSchemaAndConfigLoaded();
    if (!loaded) return;
  }
  const res = await apiFetch("/api/config/defaults", { cache: "no-cache" });
  if (res.status === 401) {
    openAuthModal("需要身份验证。");
    return;
  }
  if (!res.ok || !res.data) {
    showToast("获取默认配置失败。", "danger");
    return;
  }
  clearLocalWidgetState();
  state.corruptedRecovery = null;
  state.defaultsConfig = deepClone(res.data);
  state.draftConfig = deepClone(res.data);
  setValidationErrors([]);
  els.rawEditor.value = JSON.stringify(state.draftConfig, null, 2);
  setRawError("");
  recomputeDirty();
  renderBanners();
  renderSidebar();
  renderForm();
  showToast("已将默认配置载入编辑器（尚未保存）。", "warning");
}

function getPayloadForSubmit() {
  if (state.settingsSubMode === "raw") {
    const parsed = parseRawEditorJson();
    if (!parsed.ok) {
      setRawError(`JSON 语法错误：${parsed.error}`);
      showToast("请先修复 JSON 语法错误后再继续。", "danger");
      return null;
    }
    setRawError("");
    return parsed.value;
  }
  if (state.widgetParseErrors.size > 0) {
    const first = focusFirstWidgetError();
    showToast(
      `请先修正「${first.path}」中的无效输入再保存：${first.message}`,
      "danger"
    );
    return null;
  }
  return state.draftConfig;
}

async function handleValidateRaw() {
  const payload = getPayloadForSubmit();
  if (!payload) return;

  const res = await apiFetch("/api/config/validate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  if (res.status === 401) {
    openAuthModal("需要身份验证。");
    return;
  }
  if (res.ok && res.data?.valid) {
    clearLocalWidgetState();
    setValidationErrors([]);
    setRawError("");
    state.draftConfig = deepClone(res.data.normalized);
    els.rawEditor.value = JSON.stringify(res.data.normalized, null, 2);
    renderBanners();
    renderSidebar();
    showToast("配置校验通过。", "success");
    return;
  }
  const errors = res.data?.errors || [];
  setValidationErrors(errors);
  renderBanners();
  renderSidebar();
  const formatted = formatRawErrorsSummary(errors);
  setRawError(formatted || res.data?.detail || "配置校验失败。");
  showToast(`配置校验失败（共 ${errors.length} 处错误）。`, "danger");
}

async function handleSave() {
  if (state.saving) return;
  const payload = getPayloadForSubmit();
  if (!payload) return;

  state.saving = true;
  els.btnSave.disabled = true;
  els.btnSave.textContent = "保存中...";

  try {
    const res = await apiFetch("/api/config", {
      method: "PUT",
      body: JSON.stringify(payload),
    });

    if (res.status === 401) {
      openAuthModal("访问令牌无效，请重新输入。");
      return;
    }

    if (res.ok && res.data?.saved) {
      const prevNapcatJson = JSON.stringify(state.savedConfig?.napcat || null);
      clearLocalWidgetState();
      state.corruptedRecovery = null;
      state.configExists = true;
      state.savedConfig = deepClone(res.data.config);
      state.draftConfig = deepClone(res.data.config);
      const saveRequiresRestart = Boolean(res.data.restart_required);
      state.restartRequired = Boolean(
        state.restartRequired || saveRequiresRestart
      );
      syncDryRunState(
        Boolean(state.savedConfig?.napcat?.dry_run),
        Array.isArray(state.savedConfig?.napcat?.dry_run_groups)
          ? state.savedConfig.napcat.dry_run_groups
          : [],
        state.savedConfig?.napcat?.dry_run_overrides
      );
      setValidationErrors([]);
      setRawError("");
      els.rawEditor.value = JSON.stringify(state.draftConfig, null, 2);
      recomputeDirty();
      renderBanners();
      renderSidebar();
      renderForm();
      const cfgPathLabel = state.meta?.config_path || "config.json";
      showToast(
        saveRequiresRestart
          ? `配置已保存到 ${cfgPathLabel}，部分变更需重启 Spectra-bot 生效。`
          : `配置已保存到 ${cfgPathLabel} 并立即生效（无需重启）。`,
        "success",
        5500
      );
      if (JSON.stringify(state.savedConfig?.napcat || null) !== prevNapcatJson) {
        void loadOverview();
      }
      return;
    }

    const errors = res.data?.errors || [];
    setValidationErrors(errors);
    renderBanners();
    renderSidebar();

    if (state.settingsSubMode === "raw") {
      const formatted = formatRawErrorsSummary(errors);
      setRawError(formatted || res.data?.detail || "保存配置失败。");
    } else {
      // Jump to first section containing an error if current section has none
      if (errors.length > 0 && countSectionErrors(state.activeSection) === 0) {
        const firstSection = errors[0]?.loc?.[0];
        if (firstSection && state.schema?.properties?.[firstSection]) {
          state.activeSection = String(firstSection);
          renderSidebar();
        }
      }
      renderForm();
    }
    showToast(
      errors.length > 0
        ? `配置校验失败（共 ${errors.length} 处错误）。`
        : res.data?.detail || "保存配置失败。",
      "danger"
    );
  } catch (err) {
    showToast(
      `保存时发生网络错误：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.saving = false;
    els.btnSave.disabled = false;
    els.btnSave.textContent = "保存";
  }
}

/* ---------- Diary Manager ---------- */

const DIARY_TIER_META = {
  normal: { label: "日常", cls: "persona-badge" },
  important: { label: "重要", cls: "persona-badge persona-badge-accent" },
  heart: { label: "珍藏", cls: "persona-badge persona-badge-warning" },
};

function makeDiaryBadge(text, cls = "persona-badge") {
  const span = document.createElement("span");
  span.className = cls;
  span.textContent = text;
  return span;
}

function makeDiaryTextCard(title, body, extraClass = "") {
  const card = document.createElement("article");
  card.className = extraClass ? `diary-card ${extraClass}` : "diary-card";
  const h3 = document.createElement("h3");
  h3.className = "diary-card-title";
  h3.textContent = title;
  const p = document.createElement("p");
  p.className = "diary-body";
  p.textContent = body && body.trim() ? body : "（暂无内容）";
  card.append(h3, p);
  return card;
}

function renderDiaryList() {
  if (!els.diaryList) return;
  if (els.btnDiaryGenerate) {
    els.btnDiaryGenerate.disabled = state.diaryGenerating || !state.diaryCanGenerate;
    els.btnDiaryGenerate.title = state.diaryCanGenerate
      ? "立即生成或重算所选日期的日记"
      : "独立配置台模式未连接机器人运行时，无法在线生成日记";
  }
  els.diaryList.textContent = "";
  if (state.diaries.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-search";
    empty.textContent = "暂无日记记录，可在右上角选择日期后点击「立即生成/重算」。";
    els.diaryList.appendChild(empty);
    return;
  }

  for (const item of state.diaries) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `diary-list-item${item.diary_date === state.selectedDiaryDate ? " active" : ""}`;
    btn.addEventListener("click", () => {
      void loadDiaryDetail(item.diary_date);
    });

    const top = document.createElement("div");
    top.className = "diary-item-top";
    const dateSpan = document.createElement("span");
    dateSpan.className = "mono";
    dateSpan.textContent = item.diary_date;
    const tierInfo = DIARY_TIER_META[item.tier] || DIARY_TIER_META.normal;
    top.append(dateSpan, makeDiaryBadge(tierInfo.label, tierInfo.cls));

    const titleEl = document.createElement("div");
    titleEl.className = "diary-item-title";
    titleEl.textContent = `《${item.title || "无题"}》`;

    const meta = document.createElement("div");
    meta.className = "diary-item-meta";
    meta.textContent = `心情：${item.mood || "平静"} · ${item.session_count || 0} 个会话`;

    btn.append(top, titleEl, meta);
    els.diaryList.appendChild(btn);
  }
}

function renderDiaryDetail() {
  if (!els.diaryDetail) return;
  els.diaryDetail.textContent = "";
  const diary = state.selectedDiaryDetail;
  const sessions = state.selectedDiarySessions || [];
  if (!diary && sessions.length === 0) {
    const empty = document.createElement("div");
    empty.className = "loading-state";
    empty.textContent = "请选择左侧日期查看日记详情，或点击「立即生成/重算」。";
    els.diaryDetail.appendChild(empty);
    return;
  }

  if (diary) {
    const banner = document.createElement("article");
    banner.className = "diary-card";
    const head = document.createElement("div");
    head.className = "diary-meta-row";
    const h3 = document.createElement("h3");
    h3.className = "diary-card-title";
    h3.textContent = `《${diary.title || "无题"}》`;
    const badges = document.createElement("div");
    badges.className = "diary-meta-row";
    const tierInfo = DIARY_TIER_META[diary.tier] || DIARY_TIER_META.normal;
    const btnDiaryTrace = document.createElement("button");
    btnDiaryTrace.type = "button";
    btnDiaryTrace.className = "btn btn-secondary btn-sm bg-trace-trigger-btn";
    btnDiaryTrace.dataset.bgTraceDiary = diary.diary_date;
    btnDiaryTrace.textContent = "查看生成 Trace";
    btnDiaryTrace.addEventListener("click", () => {
      void openDiaryTraceModal(diary.diary_date);
    });
    badges.append(
      makeDiaryBadge(diary.diary_date, "pill mono"),
      makeDiaryBadge(`心情：${diary.mood || "平静"}`, "pill"),
      makeDiaryBadge(tierInfo.label, tierInfo.cls),
      makeDiaryBadge(
        diary.brief_pushed_at > 0 ? "早报已推送" : "早报未推送",
        diary.brief_pushed_at > 0
          ? "persona-badge persona-badge-default"
          : "persona-badge"
      ),
      btnDiaryTrace
    );
    head.append(h3, badges);
    banner.appendChild(head);

    if (diary.signature_text) {
      const sigRow = document.createElement("div");
      sigRow.className = "diary-item-meta";
      sigRow.textContent = `自动更新的个性签名：${diary.signature_text}`;
      banner.appendChild(sigRow);
    }
    els.diaryDetail.appendChild(banner);
    els.diaryDetail.appendChild(makeDiaryTextCard("公开日记", diary.public_diary));
    els.diaryDetail.appendChild(
      makeDiaryTextCard(
        "私密心事日记（仅主人可见）",
        diary.private_diary,
        "diary-card-private"
      )
    );
    els.diaryDetail.appendChild(makeDiaryTextCard("主人昨日简报", diary.owner_brief));
  }

  const sessCard = document.createElement("article");
  sessCard.className = "diary-card";
  const sessHeading = document.createElement("h3");
  sessHeading.className = "diary-card-title";
  sessHeading.textContent = `各群聊 / 私聊 Subagent 笔记与权重明细（${sessions.length}）`;
  sessCard.appendChild(sessHeading);

  if (sessions.length === 0) {
    const empty = document.createElement("div");
    empty.className = "diary-item-meta";
    empty.textContent = "该日期暂无子代理会话笔记。";
    sessCard.appendChild(empty);
  } else {
    const wrap = document.createElement("div");
    wrap.className = "diary-session-list";
    for (const s of sessions) {
      const sc = document.createElement("div");
      sc.className = "diary-session-card";
      const top = document.createElement("div");
      top.className = "diary-meta-row";
      const left = document.createElement("div");
      left.className = "diary-meta-row";
      left.append(
        makeDiaryBadge(
          s.is_private ? "[私密单聊]" : "[公开群聊]",
          s.is_private
            ? "persona-badge persona-badge-warning"
            : "persona-badge persona-badge-accent"
        ),
        makeDiaryBadge(s.session_key, "pill mono")
      );
      const right = document.createElement("div");
      right.className = "diary-meta-row";
      const btnSubTrace = document.createElement("button");
      btnSubTrace.type = "button";
      btnSubTrace.className = "btn btn-secondary btn-xs bg-trace-trigger-btn";
      btnSubTrace.dataset.bgTraceSession = s.session_key || "";
      btnSubTrace.textContent = "Trace";
      btnSubTrace.addEventListener("click", () => {
        const targetDate = diary?.diary_date || state.selectedDiaryDate || "";
        void openDiaryTraceModal(targetDate, {
          highlightSessionKey: s.session_key || "",
        });
      });
      right.append(
        makeDiaryBadge(`权重 ${Number(s.weight || 0).toFixed(2)}`, "pill mono"),
        makeDiaryBadge(`Jev 价值 ${Number(s.worth_score || 0).toFixed(2)}`, "pill mono"),
        makeDiaryBadge(
          `消息 ${s.user_msg_count || 0}/${s.bot_msg_count || 0}`,
          "pill mono"
        ),
        makeDiaryBadge(`心情：${s.mood || "平静"}`, "pill"),
        btnSubTrace
      );
      top.append(left, right);
      sc.appendChild(top);

      const sumP = document.createElement("p");
      sumP.className = "diary-body";
      sumP.textContent = s.summary || "（无摘要）";
      sc.appendChild(sumP);

      if (Array.isArray(s.highlights) && s.highlights.length > 0) {
        const ul = document.createElement("ul");
        ul.className = "diary-hl-list";
        for (const hl of s.highlights) {
          const li = document.createElement("li");
          li.textContent = hl;
          ul.appendChild(li);
        }
        sc.appendChild(ul);
      }
      if (s.unspoken_thought) {
        const ut = document.createElement("div");
        ut.className = "diary-item-meta";
        ut.textContent = `心里话：${s.unspoken_thought}`;
        sc.appendChild(ut);
      }
      if (s.owner_watch_item) {
        const ow = document.createElement("div");
        ow.className = "diary-item-meta";
        ow.textContent = `主人关注点：${s.owner_watch_item}`;
        sc.appendChild(ow);
      }
      wrap.appendChild(sc);
    }
    sessCard.appendChild(wrap);
  }
  els.diaryDetail.appendChild(sessCard);
}

async function loadDiaryDetail(diaryDate) {
  if (!diaryDate) return;
  const reqSeq = ++state.diaryDetailReqSeq;
  state.selectedDiaryDate = diaryDate;
  renderDiaryList();

  const cached = state.diaryDetailCache.get(diaryDate);
  if (cached) {
    state.selectedDiaryDetail = cached.diary;
    state.selectedDiarySessions = cached.sessions;
    renderDiaryDetail();
  } else if (els.diaryDetail) {
    els.diaryDetail.textContent = "";
    const loading = document.createElement("div");
    loading.className = "loading-state";
    loading.textContent = `正在加载 ${diaryDate} 日记详情...`;
    els.diaryDetail.appendChild(loading);
  }

  try {
    const res = await apiFetch(`/api/diaries/${encodeURIComponent(diaryDate)}`);
    if (reqSeq !== state.diaryDetailReqSeq) return;
    const data = res.data || {};
    if (res.status === 401) {
      openAuthModal("请输入访问令牌以查看日记。");
      return;
    }
    if (!res.ok) {
      if (!cached) {
        showToast(data.detail || "加载日记详情失败。", "danger");
      }
      return;
    }
    const diary = data.diary || null;
    const sessions = Array.isArray(data.sessions) ? data.sessions : [];
    state.diaryDetailCache.set(diaryDate, { diary, sessions });
    state.selectedDiaryDetail = diary;
    state.selectedDiarySessions = sessions;
    renderDiaryDetail();
  } catch (err) {
    if (reqSeq !== state.diaryDetailReqSeq) return;
    if (!cached) {
      showToast(
        `加载日记详情失败：${err instanceof Error ? err.message : String(err)}`,
        "danger"
      );
    }
  }
}

async function loadDiaries(
  preferredDate = "",
  { prefetchedRes = null, silent = false } = {}
) {
  const reqSeq = ++state.diariesReqSeq;
  if (!state.diariesLoaded && state.diaries.length === 0 && !prefetchedRes) {
    if (els.diaryList) {
      els.diaryList.textContent = "";
      const loading = document.createElement("div");
      loading.className = "loading-state";
      loading.textContent = "正在加载日记列表...";
      els.diaryList.appendChild(loading);
    }
  }
  const params = new URLSearchParams({ limit: "30", include_latest: "1" });
  if (preferredDate) params.set("preferred_date", preferredDate);
  try {
    let res;
    if (prefetchedRes && !prefetchedRes.__error) {
      res = prefetchedRes;
    } else if (prefetchedRes && prefetchedRes.__error) {
      throw prefetchedRes.__error;
    } else {
      res = await apiFetch(`/api/diaries?${params.toString()}`);
    }
    if (reqSeq !== state.diariesReqSeq) return false;
    const data = res.data || {};
    if (res.status === 401) {
      openAuthModal("请输入访问令牌以查看日记。");
      return false;
    }
    if (!res.ok) {
      if (!silent) showToast(data.detail || "加载日记列表失败。", "danger");
      return false;
    }
    state.diaries = Array.isArray(data.diaries) ? data.diaries : [];
    state.diariesLoaded = true;
    state.diaryCanGenerate = Boolean(data.can_generate);
    if (els.btnDiaryGenerate) {
      els.btnDiaryGenerate.disabled = !state.diaryCanGenerate || state.diaryGenerating;
    }
    const target =
      preferredDate && state.diaries.some((d) => d.diary_date === preferredDate)
        ? preferredDate
        : state.selectedDiaryDate &&
            state.diaries.some((d) => d.diary_date === state.selectedDiaryDate)
          ? state.selectedDiaryDate
          : state.diaries[0]?.diary_date || "";
    state.selectedDiaryDate = target;
    renderDiaryList();

    const hasInlineLatest =
      Boolean(target) &&
      data.latest_date === target &&
      (Object.prototype.hasOwnProperty.call(data, "latest_diary") ||
        Object.prototype.hasOwnProperty.call(data, "latest_sessions"));

    if (hasInlineLatest) {
      const diary = data.latest_diary || null;
      const sessions = Array.isArray(data.latest_sessions)
        ? data.latest_sessions
        : [];
      state.diaryDetailCache.set(target, { diary, sessions });
      state.selectedDiaryDetail = diary;
      state.selectedDiarySessions = sessions;
      renderDiaryDetail();
    } else if (target) {
      await loadDiaryDetail(target);
    } else {
      state.selectedDiaryDetail = null;
      state.selectedDiarySessions = [];
      renderDiaryDetail();
    }
    return true;
  } catch (err) {
    if (reqSeq !== state.diariesReqSeq) return false;
    if (!silent) {
      showToast(
        `加载日记列表失败：${err instanceof Error ? err.message : String(err)}`,
        "danger"
      );
    }
    return false;
  }
}

async function handleGenerateDiary() {
  if (state.diaryGenerating || !state.diaryCanGenerate) return;
  state.diaryGenerating = true;
  if (els.btnDiaryGenerate) {
    els.btnDiaryGenerate.disabled = true;
    els.btnDiaryGenerate.textContent = "生成中...";
  }
  try {
    const dateVal = els.diaryGenDate ? els.diaryGenDate.value.trim() : "";
    const res = await apiFetch("/api/diaries/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ diary_date: dateVal, force: true }),
    });
    const data = res.data || {};
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证后再生成日记。");
      return;
    }
    if (!res.ok) {
      showToast(data.detail || "生成日记失败。", "danger");
      return;
    }
    if (data.generated) {
      state.diaryDetailCache.clear();
      showToast(`已生成 ${data.diary_date} 的日记。`, "success");
      await loadDiaries(data.diary_date);
    } else {
      showToast(`${data.diary_date} 当天暂无足够聊天记录可生成日记。`, "info");
    }
  } catch (err) {
    showToast(
      `生成日记请求失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.diaryGenerating = false;
    if (els.btnDiaryGenerate) {
      els.btnDiaryGenerate.textContent = "立即生成/重算";
      els.btnDiaryGenerate.disabled = !state.diaryCanGenerate;
    }
  }
}

/* ---------- Logs & Trace Viewer ---------- */

function stopLogsPolling() {
  if (state.logsPollTimer !== null) {
    window.clearInterval(state.logsPollTimer);
    state.logsPollTimer = null;
  }
}

function startLogsPolling() {
  stopLogsPolling();
  if (!state.logsAutoRefresh || state.activePage !== "logs") return;
  state.logsPollTimer = window.setInterval(() => {
    if (state.activePage !== "logs") {
      stopLogsPolling();
      return;
    }
    void refreshActiveLogsView();
  }, 3000);
}

function switchLogsSubTab(subTab) {
  state.logsSubTab = subTab === "traces" ? "traces" : "runtime";
  const isRuntime = state.logsSubTab === "runtime";
  if (els.logsTabRuntime) {
    els.logsTabRuntime.classList.toggle("active", isRuntime);
    els.logsTabRuntime.setAttribute("aria-selected", String(isRuntime));
  }
  if (els.logsTabTraces) {
    els.logsTabTraces.classList.toggle("active", !isRuntime);
    els.logsTabTraces.setAttribute("aria-selected", String(!isRuntime));
  }
  if (els.logsRuntimePane) {
    els.logsRuntimePane.classList.toggle("hidden", !isRuntime);
  }
  if (els.logsTracesPane) {
    els.logsTracesPane.classList.toggle("hidden", isRuntime);
  }
  void refreshActiveLogsView();
}

function scheduleLogsFilterRefresh() {
  if (state.logsFilterTimer !== null) {
    window.clearTimeout(state.logsFilterTimer);
  }
  state.logsFilterTimer = window.setTimeout(() => {
    void refreshActiveLogsView();
  }, 250);
}

async function refreshActiveLogsView() {
  if (state.logsSubTab === "traces") {
    await loadTraces();
  } else {
    await loadRuntimeLogs();
  }
}

function renderRuntimeLogs() {
  if (!els.logsConsole) return;
  if (els.logsSourcePill) {
    const srcLabel = state.logsSource === "memory" ? "内存缓冲" : "日志文件";
    els.logsSourcePill.textContent = `来源：${srcLabel}（${state.logsItems.length} 条）`;
    els.logsSourcePill.title = state.logsFilePath || "";
  }
  els.logsConsole.textContent = "";
  if (state.logsItems.length === 0) {
    const empty = document.createElement("div");
    empty.className = "loading-state";
    empty.textContent = "暂无匹配的运行日志。";
    els.logsConsole.appendChild(empty);
    return;
  }
  const frag = document.createDocumentFragment();
  for (const item of state.logsItems) {
    const row = document.createElement("div");
    row.className = "log-row";

    const ts = document.createElement("span");
    ts.className = "log-ts";
    ts.textContent = item.timestamp || "";

    const lvl = document.createElement("span");
    const lvlName = String(item.level || "INFO").toUpperCase();
    lvl.className = `log-lvl log-lvl-${lvlName}`;
    lvl.textContent = lvlName;

    const mod = document.createElement("span");
    mod.className = "log-logger";
    mod.textContent = item.logger_name || "";
    mod.title = item.logger_name || "";

    const msg = document.createElement("span");
    msg.className = "log-msg";
    msg.textContent = item.message || "";

    row.append(ts, lvl, mod, msg);
    frag.appendChild(row);
  }
  els.logsConsole.appendChild(frag);
  els.logsConsole.scrollTop = els.logsConsole.scrollHeight;
}

async function loadRuntimeLogs() {
  try {
    const params = new URLSearchParams({ limit: "200" });
    const level = els.logsLevelFilter?.value.trim() || "";
    const logger = els.logsLoggerFilter?.value.trim() || "";
    const q = els.logsQueryFilter?.value.trim() || "";
    if (level) params.set("level", level);
    if (logger) params.set("logger", logger);
    if (q) params.set("q", q);
    const res = await apiFetch(`/api/logs?${params.toString()}`);
    const data = res.data || {};
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("请输入访问令牌以查看运行日志。");
      return;
    }
    if (!res.ok) {
      showToast(data.detail || "加载运行日志失败。", "danger");
      return;
    }
    state.logsItems = Array.isArray(data.items) ? data.items : [];
    state.logsSource = data.source || "file";
    state.logsFilePath = data.file_path || "";
    renderRuntimeLogs();
  } catch (err) {
    showToast(
      `加载运行日志失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  }
}

async function handleClearLogs() {
  try {
    const res = await apiFetch("/api/logs/clear", { method: "POST" });
    const data = res.data || {};
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证后再清空日志。");
      return;
    }
    if (!res.ok) {
      showToast(data.detail || "清空日志缓冲失败。", "danger");
      return;
    }
    showToast("已清空内存日志缓冲。", "success");
    await loadRuntimeLogs();
  } catch (err) {
    showToast(
      `清空日志缓冲失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  }
}

function renderTraces() {
  if (els.tracesStatsBar) {
    els.tracesStatsBar.textContent = "";
    const st = state.tracesStats || {};
    const pills = [
      `总数：${st.total ?? 0}`,
      `已回复：${st.replied_count ?? 0}`,
      `已过滤：${st.filtered_count ?? 0}`,
      `Shadow：${st.shadow_count ?? 0}`,
      `异常：${st.error_count ?? 0}`,
      `平均耗时：${Number(st.avg_latency_ms || 0).toFixed(1)} ms`,
    ];
    for (const label of pills) {
      els.tracesStatsBar.appendChild(makeDiaryBadge(label, "pill mono"));
    }
  }
  if (!els.tracesList) return;
  els.tracesList.textContent = "";
  if (state.tracesEntries.length === 0) {
    const empty = document.createElement("div");
    empty.className = "loading-state";
    empty.textContent = state.tracesEnabled
      ? "暂无匹配的决策遥测记录。"
      : "当前配置未启用追踪日志（trace.enabled = false）。";
    els.tracesList.appendChild(empty);
    return;
  }
  const frag = document.createDocumentFragment();
  for (const item of state.tracesEntries) {
    const card = document.createElement("div");
    card.className = item.error ? "trace-card trace-card-error" : "trace-card";

    const top = document.createElement("div");
    top.className = "diary-meta-row";
    const left = document.createElement("div");
    left.className = "diary-meta-row";
    left.append(
      makeDiaryBadge(item.timestamp || "", "pill mono"),
      makeDiaryBadge(item.session_key || "-", "pill mono"),
      makeDiaryBadge(
        item.reason || "-",
        item.reply_sent
          ? "persona-badge persona-badge-accent"
          : "persona-badge"
      )
    );
    if (item.dry_run) {
      left.appendChild(
        makeDiaryBadge("DRY-RUN", "persona-badge persona-badge-warning")
      );
    }
    const right = document.createElement("div");
    right.className = "diary-meta-row";
    if (item.jev_reply_probability != null) {
      right.appendChild(
        makeDiaryBadge(
          `Jev ${Number(item.jev_reply_probability).toFixed(2)}`,
          "pill mono"
        )
      );
    }
    if (item.effort) {
      right.appendChild(makeDiaryBadge(`effort:${item.effort}`, "pill mono"));
    }
    if (item.total_latency_ms != null) {
      right.appendChild(
        makeDiaryBadge(`${Number(item.total_latency_ms).toFixed(1)} ms`, "pill mono")
      );
    }
    top.append(left, right);
    card.appendChild(top);

    const meta = document.createElement("div");
    meta.className = "diary-meta-row";
    if (item.llm_model) {
      meta.appendChild(makeDiaryBadge(`模型：${item.llm_model}`, "pill mono"));
    }
    const tools = Array.isArray(item.tool_calls) ? item.tool_calls : [];
    if (tools.length > 0) {
      meta.appendChild(makeDiaryBadge(`工具：${tools.join(", ")}`, "pill mono"));
    }
    const inTok = (item.input_other_tokens || 0) + (item.input_cached_tokens || 0);
    const outTok = item.output_tokens || 0;
    if (inTok > 0 || outTok > 0) {
      meta.appendChild(
        makeDiaryBadge(`Token：入 ${inTok} / 出 ${outTok}`, "pill mono")
      );
    }
    if (meta.childNodes.length > 0) {
      card.appendChild(meta);
    }
    if (item.error) {
      const errEl = document.createElement("div");
      errEl.className = "trace-err-text mono";
      errEl.textContent = `错误：${item.error}`;
      card.appendChild(errEl);
    }
    frag.appendChild(card);
  }
  els.tracesList.appendChild(frag);
}

async function loadTraces() {
  try {
    const params = new URLSearchParams({ limit: "100" });
    const sk = els.tracesSessionFilter?.value.trim() || "";
    const reason = els.tracesReasonFilter?.value.trim() || "";
    const q = els.tracesQueryFilter?.value.trim() || "";
    if (sk) params.set("session_key", sk);
    if (reason) params.set("reason", reason);
    if (q) params.set("q", q);
    if (els.tracesOnlyReplied?.checked) params.set("only_replied", "true");
    if (els.tracesOnlyErrors?.checked) params.set("only_errors", "true");

    const res = await apiFetch(`/api/traces?${params.toString()}`);
    const data = res.data || {};
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("请输入访问令牌以查看决策遥测。");
      return;
    }
    if (!res.ok) {
      showToast(data.detail || "加载决策遥测失败。", "danger");
      return;
    }
    state.tracesEnabled = data.enabled !== false;
    state.tracesEntries = Array.isArray(data.entries) ? data.entries : [];
    state.tracesStats = data.stats || null;
    renderTraces();
  } catch (err) {
    showToast(
      `加载决策遥测失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  }
}

/* ---------- Overview Dashboard ---------- */

const OVERVIEW_FEATURE_ITEMS = [
  { key: "vision_enabled", label: "视觉识图", section: "vision" },
  { key: "memory_enabled", label: "长期记忆", section: "memory" },
  { key: "stickers_enabled", label: "表情包", section: "stickers" },
  { key: "poke_enabled", label: "拍一拍互动", section: "poke" },
  { key: "proactive_enabled", label: "主动私聊", section: "proactive" },
  { key: "diary_enabled", label: "每日日记", section: "diary" },
  { key: "signature_enabled", label: "个性签名", section: "signature" },
  { key: "web_search_enabled", label: "联网搜索", section: "web_search" },
  { key: "sleep_enabled", label: "拟人化睡眠", section: "sleep" },
  { key: "director_model", label: "群聊场控", section: "director", alwaysOn: true },
];

export const USAGE_SCENE_LABELS = {
  chat_reply: "主聊天回复",
  bedtime_goodnight: "睡前自然道晚安",
  owner_notify: "主人通知",
  proactive: "主动私聊",
  memory_extract: "记忆提取",
  profile_observe: "画像观察",
  profile_synthesis: "凌晨画像合成",
  profile_compress: "画像压缩",
  diary_session: "日记片段",
  diary_summary: "日记汇总",
  signature: "个性签名",
  vision_inbound: "入站识图",
  vision_sticker: "表情包打标",
  vision_tool: "按需识图",
  sticker_agent: "表情包助手",
  sticker_agent_vision: "表情包助手看图",
  sticker_ai_edit: "表情包 AI 纠错",
  sticker_ai_edit_vision: "表情包 AI 看图纠错",
  embedding_memory: "记忆向量",
  embedding_sticker: "表情包向量",
  embedding_reembed: "记忆重嵌入",
  embedding_sticker_reembed: "表情包重嵌入",
  embedding_kb: "知识库向量",
  character_detective: "角色侦探",
  detective_extract: "角色侦探提取",
  detective_verify: "角色侦探核验",
  kb_web_distill: "知识库联网提炼",
  kb_public_ref_fallback: "知识库公开指代兜底",
  kb_same_referent: "知识库同指代判定",
  jev_gate: "Jev 群聊门控",
  jev_continuity: "Jev 话题连续性",
  jev_rerank: "Jev 记忆重排",
  jev_sticker: "Jev 表情包选图",
  jev_sticker_collect: "Jev 表情包收藏审核",
  jev_diary: "Jev 日记筛选",
  jev_still_fits: "Jev 发送前过时复核",
  jev_post_draft: "Jev 发前双检",
  director: "群聊场控 (Director)",
  critic_gate: "发前品控闸 (Critic)",
  consolidate_topic: "话题沉淀",
  diary: "日记生成",
  embedding: "语义向量",
  vision: "视觉识图",
  llm_compaction: "上下文压缩",
  preset_test: "预设连通性测试",
  llm: "通用 LLM",
};

const USAGE_KIND_META = {
  llm: { label: "LLM", cls: "usage-kind-badge is-llm" },
  director: { label: "Director", cls: "usage-kind-badge is-director" },
  vision: { label: "Vision", cls: "usage-kind-badge is-vision" },
  embedding: { label: "Embedding", cls: "usage-kind-badge is-embedding" },
  jev: { label: "Jev", cls: "usage-kind-badge is-jev" },
};

export const USAGE_AGENT_META = {
  speaker: { label: "Speaker 主回复", shortLabel: "Speaker", color: "#3b82f6" },
  director: { label: "Director 场控", shortLabel: "Director", color: "#8b5cf6" },
  vision: { label: "Vision 识图", shortLabel: "Vision", color: "#10b981" },
  memory: { label: "Memory 记忆", shortLabel: "Memory", color: "#06b6d4" },
  profile: { label: "Profile 画像", shortLabel: "Profile", color: "#f59e0b" },
  diary: { label: "Diary 日记", shortLabel: "Diary", color: "#ec4899" },
  jev: { label: "Jev 门控", shortLabel: "Jev", color: "#ef4444" },
  embedding_kb: { label: "Embedding & KB", shortLabel: "Emb/KB", color: "#64748b" },
  sticker_agent: { label: "表情包助手", shortLabel: "表情包助手", color: "#14b8a6" },
};

export function formatUsageAgentLabel(agent) {
  const key = String(agent || "").trim().toLowerCase();
  return USAGE_AGENT_META[key]?.label || key || "未知 Agent";
}

export function classifyCacheHitTier(rate) {
  if (rate === null || rate === undefined || !Number.isFinite(Number(rate))) {
    return "none";
  }
  const n = Number(rate);
  if (n >= 0.7) return "high";
  if (n >= 0.4) return "mid";
  return "low";
}

export function formatUsageSceneLabel(scene) {
  const key = String(scene || "").trim();
  return USAGE_SCENE_LABELS[key] || key || "未知场景";
}

export function formatFullNumber(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "0";
  return Math.round(n).toLocaleString("en-US");
}

export function formatCompactNumber(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "0";
  const abs = Math.abs(n);
  const trimZero = (str) => str.replace(/\.0$/, "");
  if (abs >= 1e9) return `${trimZero((n / 1e9).toFixed(1))}B`;
  if (abs >= 1e6) return `${trimZero((n / 1e6).toFixed(1))}M`;
  if (abs >= 1e3) return `${trimZero((n / 1e3).toFixed(1))}K`;
  return String(Math.round(n));
}

export function formatCacheHitRate(rate) {
  if (rate == null || rate === "" || !Number.isFinite(Number(rate))) return "—";
  return `${(Number(rate) * 100).toFixed(1)}%`;
}

export function formatLatencyMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n <= 0) return "—";
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${Math.round(n)} ms`;
}

export function formatUptimeDuration(uptimeSec) {
  if (uptimeSec == null || uptimeSec === "" || !Number.isFinite(Number(uptimeSec))) {
    return "仅配置模式";
  }
  const total = Math.max(0, Math.floor(Number(uptimeSec)));
  const days = Math.floor(total / 86400);
  const hours = Math.floor((total % 86400) / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (days > 0) return `已运行 ${days} 天 ${hours} 小时 ${mins} 分`;
  if (hours > 0) return `已运行 ${hours} 小时 ${mins} 分`;
  if (mins > 0) return `已运行 ${mins} 分 ${secs} 秒`;
  return `已运行 ${secs} 秒`;
}

export function formatMuteRemaining(remainingSec) {
  if (remainingSec == null || remainingSec === "" || !Number.isFinite(Number(remainingSec))) {
    return "直至解禁";
  }
  const total = Math.max(0, Math.floor(Number(remainingSec)));
  const days = Math.floor(total / 86400);
  const hours = Math.floor((total % 86400) / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (days > 0) return `剩余 ${days} 天 ${hours} 小时`;
  if (hours > 0) return `剩余 ${hours} 小时 ${mins} 分`;
  if (mins > 0) return `剩余 ${mins} 分 ${secs} 秒`;
  return `剩余 ${secs} 秒`;
}

function renderOverview() {
  const d = state.overviewData;
  if (!d) return;

  if (els.overviewKpiGrid) {
    els.overviewKpiGrid.textContent = "";
    const bot = d.bot || {};
    const personas = d.personas || {};
    const stickers = d.stickers || {};
    const memories = d.memories || {};
    const traces = d.traces || {};
    const diaries = d.diaries || {};
    const todayUsage = d.today_usage || {};
    const uptimeSec = d.uptime_sec ?? d.status?.uptime_sec ?? null;
    const uptimeText = formatUptimeDuration(uptimeSec);

    const ownerTransports = Array.isArray(d.owner_transports)
      ? d.owner_transports
      : [];
    const transportLabels = ownerTransports
      .map((t) => String(t?.name || "").trim().toUpperCase())
      .filter(Boolean);
    const ownerStatusText = bot.owner_qq
      ? `主人 QQ：${bot.owner_qq}${
          transportLabels.length > 0 ? `（通道：${transportLabels.join(" / ")}）` : ""
        }`
      : "主人 QQ：未配置（点击设置）";

    const todayTokens = Number(todayUsage.total_tokens || 0);
    const todayReqs = Number(todayUsage.request_count || 0);
    const todayErrs = Number(todayUsage.error_count || 0);
    const todayLocalHits = Number(todayUsage.local_cache_hits || 0);
    const todayHitRate = formatCacheHitRate(todayUsage.cache_hit_rate);
    const todayUsageSubParts = [`请求 ${formatFullNumber(todayReqs)} 次`];
    if (todayErrs > 0) todayUsageSubParts.push(`失败 ${formatFullNumber(todayErrs)}`);
    if (todayLocalHits > 0) todayUsageSubParts.push(`省调 ${formatFullNumber(todayLocalHits)}`);
    todayUsageSubParts.push("点击查看多模型用量统计");

    const kpis = [
      {
        title: "运行与连接",
        badge: bot.name || "Spectra",
        badgeCls: d.bot_running
          ? "persona-badge badge-success"
          : "persona-badge persona-badge-accent",
        value: d.bot_running ? uptimeText : "仅配置模式",
        sub: `${d.bot_running ? "随 Bot 运行" : "独立配置台"} · ${
          bot.napcat_ws || "ws://127.0.0.1:8080/onebot/v11/ws"
        } · ${formatEnumLabel(bot.access_mode || "blacklist")} · ${ownerStatusText}`,
        jumpSettings: "access",
        focusField: "access.owner_qq",
      },
      {
        title: "今日模型用量",
        badge:
          todayUsage.cache_hit_rate != null
            ? `缓存命中 ${todayHitRate}`
            : "今日统计",
        badgeCls:
          todayErrs > 0
            ? "persona-badge persona-badge-warning"
            : "persona-badge persona-badge-accent",
        value:
          todayTokens > 0
            ? `${formatCompactNumber(todayTokens)} Tokens`
            : `${formatFullNumber(todayReqs)} 次请求`,
        valueTitle:
          todayTokens > 0
            ? `今日总计 ${formatFullNumber(todayTokens)} Tokens（输入 ${formatFullNumber(
                todayUsage.input_tokens || 0
              )} / 输出 ${formatFullNumber(todayUsage.output_tokens || 0)}）`
            : "",
        sub: todayUsageSubParts.join(" · "),
        navPage: "usage",
      },
      {
        title: "人格预设",
        badge: `默认：${personas.default_persona_id || "default"}`,
        badgeCls: "persona-badge persona-badge-accent",
        value: `${personas.total ?? 0} 个预设`,
        sub: `已绑定 ${personas.bindings_count ?? 0} 个群聊/私聊专属人格`,
        navPage: "personas",
      },
      {
        title: "表情包图库",
        badge: `${stickers.categories ?? 0} 个分类`,
        badgeCls: "persona-badge",
        value: `${stickers.enabled ?? 0} / ${stickers.total ?? 0} 张`,
        sub: `已启用 ${stickers.enabled ?? 0} 张 · 点击管理图库与情绪标签`,
        navPage: "stickers",
      },
      {
        title: "长期记忆",
        badge: `黑话 ${memories.jargon_count ?? 0}`,
        badgeCls: "persona-badge persona-badge-accent",
        value: `${memories.active_items ?? 0} 条活跃`,
        sub: `已更替 ${memories.superseded_items ?? 0} · 群画像 ${
          memories.groups_count ?? 0
        } · 用户画像 ${memories.users_count ?? 0}`,
        navPage: "memories",
      },
      {
        title: "近期决策遥测",
        badge: traces.error_count > 0 ? `异常 ${traces.error_count}` : "运行平稳",
        badgeCls:
          traces.error_count > 0
            ? "persona-badge persona-badge-warning"
            : "persona-badge badge-success",
        value: `回复 ${traces.replied_count ?? 0} / ${traces.total ?? 0}`,
        sub: `平均耗时 ${Number(traces.avg_latency_ms || 0).toFixed(1)} ms · ${
          traces.enabled ? "已开启追踪" : "未开启追踪"
        }`,
        navPage: "logs",
      },
      {
        title: "日记与个性签名",
        badge: diaries.latest ? diaries.latest.diary_date : "暂无日记",
        badgeCls: "persona-badge",
        value: `共 ${diaries.total ?? 0} 篇`,
        sub: diaries.latest
          ? `最新：《${diaries.latest.title || "无题"}》· 心情：${
              diaries.latest.mood || "平静"
            }`
          : "尚未生成每日日记，点击前往日记管理",
        navPage: "diaries",
      },
    ];

    const frag = document.createDocumentFragment();
    for (const item of kpis) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "kpi-card";
      if (item.navPage) btn.setAttribute("data-nav-page", item.navPage);
      if (item.jumpSettings) btn.setAttribute("data-jump-settings", item.jumpSettings);
      if (item.focusField) btn.setAttribute("data-focus-field", item.focusField);

      const head = document.createElement("div");
      head.className = "kpi-card-head";
      const titleEl = document.createElement("span");
      titleEl.className = "kpi-title";
      titleEl.textContent = item.title;
      head.append(titleEl, makeDiaryBadge(item.badge, item.badgeCls));

      const valEl = document.createElement("div");
      valEl.className = "kpi-value";
      valEl.textContent = item.value;
      if (item.valueTitle) valEl.title = item.valueTitle;

      const subEl = document.createElement("div");
      subEl.className = "kpi-sub";
      subEl.textContent = item.sub;

      btn.append(head, valEl, subEl);
      frag.appendChild(btn);
    }
    els.overviewKpiGrid.appendChild(frag);
  }

  if (els.overviewMutedGroups) {
    els.overviewMutedGroups.textContent = "";
    const mutedGroups = Array.isArray(d.muted_groups)
      ? d.muted_groups
      : Array.isArray(d.status?.muted_groups)
        ? d.status.muted_groups
        : [];
    const head = document.createElement("div");
    head.className = "overview-muted-head";
    const titleWrap = document.createElement("div");
    titleWrap.className = "overview-muted-title-wrap";
    const titleEl = document.createElement("span");
    titleEl.className = "overview-panel-title";
    titleEl.textContent = "各群禁言状态";
    const statusBadge = makeDiaryBadge(
      mutedGroups.length === 0
        ? "群禁言：正常（无禁言群）"
        : `禁言中 ${mutedGroups.length} 个群`,
      mutedGroups.length === 0
        ? "persona-badge badge-success"
        : "persona-badge persona-badge-warning"
    );
    titleWrap.append(titleEl, statusBadge);
    head.appendChild(titleWrap);

    const uptimeSec = d.uptime_sec ?? d.status?.uptime_sec ?? null;
    const statusPills = document.createElement("div");
    statusPills.className = "overview-status-pills";
    const sleepEnabled = Boolean(d.sleep_enabled);
    const inSleep = Boolean(d.in_sleep_window);
    const sleepWin = `${d.sleep_start || "03:45"}-${d.sleep_end || "08:00"}`;
    const sleepLabel = !sleepEnabled
      ? "睡眠：关"
      : inSleep
        ? `睡眠中（${sleepWin}）`
        : `睡眠：${sleepWin}`;
    const sleepBadge = makeDiaryBadge(
      sleepLabel,
      inSleep
        ? "persona-badge persona-badge-warning"
        : sleepEnabled
          ? "pill mono"
          : "pill"
    );
    const directorModel = String(
      d.director_model || (d.features && d.features.director_model) || ""
    ).trim();
    const directorBadge = makeDiaryBadge(
      directorModel ? `场控：${directorModel}` : "群聊场控：常驻",
      "persona-badge badge-success"
    );
    const uptimePill = makeDiaryBadge(
      `运行时长：${formatUptimeDuration(uptimeSec)}`,
      "pill mono"
    );
    statusPills.append(sleepBadge, directorBadge, uptimePill);
    head.appendChild(statusPills);
    els.overviewMutedGroups.appendChild(head);

    if (mutedGroups.length > 0) {
      const list = document.createElement("div");
      list.className = "overview-muted-list";
      for (const g of mutedGroups) {
        if (!g || typeof g !== "object") continue;
        const isWhole = String(g.kind || "").toLowerCase() === "whole";
        const item = document.createElement("div");
        item.className = `muted-group-item${isWhole ? " is-whole" : ""}`;

        const info = document.createElement("div");
        info.className = "muted-group-info";
        const gName = String(g.group_name || "").trim();
        const gid = String(g.group_id || "").trim();
        const nameEl = document.createElement("span");
        nameEl.className = "muted-group-name";
        nameEl.textContent = gName || (gid ? `群 ${gid}` : "未知群聊");
        info.appendChild(nameEl);
        if (gName && gid) {
          const idEl = document.createElement("span");
          idEl.className = "muted-group-id mono";
          idEl.textContent = `群号 ${gid}`;
          info.appendChild(idEl);
        }

        const right = document.createElement("div");
        right.className = "muted-group-right";
        right.appendChild(
          makeDiaryBadge(
            isWhole ? "全员禁言" : "被单人禁言",
            isWhole
              ? "persona-badge persona-badge-danger"
              : "persona-badge persona-badge-warning"
          )
        );
        const remainEl = document.createElement("span");
        remainEl.className = "muted-group-remain mono";
        remainEl.textContent = formatMuteRemaining(g.remaining_sec);
        right.appendChild(remainEl);

        item.append(info, right);
        list.appendChild(item);
      }
      els.overviewMutedGroups.appendChild(list);
    }
  }

  if (els.overviewLatestDiary) {
    els.overviewLatestDiary.textContent = "";
    const head = document.createElement("div");
    head.className = "overview-panel-head";
    const h3 = document.createElement("h3");
    h3.className = "overview-panel-title";
    h3.textContent = "最新日记与联动签名";
    const goBtn = document.createElement("button");
    goBtn.type = "button";
    goBtn.className = "btn btn-secondary btn-sm";
    goBtn.setAttribute("data-nav-page", "diaries");
    goBtn.textContent = "查看日记管理";
    head.append(h3, goBtn);
    els.overviewLatestDiary.appendChild(head);

    const latest = d.diaries?.latest || null;
    if (!latest) {
      const empty = document.createElement("div");
      empty.className = "diary-item-meta";
      empty.textContent =
        "暂无每日日记记录。开启每日日记后，机器人将在每日结算时自动汇总各会话手记、推送主人早报并更新个性签名。";
      const actRow = document.createElement("div");
      actRow.className = "diary-meta-row";
      const cfgBtn = document.createElement("button");
      cfgBtn.type = "button";
      cfgBtn.className = "btn btn-secondary btn-sm";
      cfgBtn.setAttribute("data-jump-settings", "diary");
      cfgBtn.textContent = "前往日记策略设置";
      actRow.appendChild(cfgBtn);
      els.overviewLatestDiary.append(empty, actRow);
    } else {
      const metaRow = document.createElement("div");
      metaRow.className = "diary-meta-row";
      const titleSpan = document.createElement("strong");
      titleSpan.textContent = `《${latest.title || "无题"}》`;
      const badges = document.createElement("div");
      badges.className = "diary-meta-row";
      const tierInfo = DIARY_TIER_META[latest.tier] || DIARY_TIER_META.normal;
      badges.append(
        makeDiaryBadge(latest.diary_date || "", "pill mono"),
        makeDiaryBadge(`心情：${latest.mood || "平静"}`, "pill"),
        makeDiaryBadge(tierInfo.label, tierInfo.cls)
      );
      metaRow.append(titleSpan, badges);

      const excerpt = document.createElement("p");
      excerpt.className = "overview-diary-excerpt";
      const rawExcerpt = String(latest.public_diary_excerpt || "").trim();
      excerpt.textContent = rawExcerpt
        ? rawExcerpt.length >= 180
          ? `${rawExcerpt}…`
          : rawExcerpt
        : "（暂无公开日记摘要）";

      els.overviewLatestDiary.append(metaRow, excerpt);
      if (latest.signature_text) {
        const sig = document.createElement("div");
        sig.className = "overview-diary-sig";
        sig.textContent = `联动个性签名：${latest.signature_text}`;
        els.overviewLatestDiary.appendChild(sig);
      }
    }
  }

  if (els.overviewFeatures) {
    els.overviewFeatures.textContent = "";
    const feat = d.features || {};
    const head = document.createElement("div");
    head.className = "overview-panel-head";
    const h3 = document.createElement("h3");
    h3.className = "overview-panel-title";
    h3.textContent = "核心模型与功能模块开关";
    const llmBtn = document.createElement("button");
    llmBtn.type = "button";
    llmBtn.className = "btn btn-secondary btn-sm";
    llmBtn.setAttribute("data-jump-settings", "llm");
    llmBtn.textContent = "模型设置";
    head.append(h3, llmBtn);

    const modelGrid = document.createElement("div");
    modelGrid.className = "overview-model-grid";
    const models = [
      { label: "主对话模型", val: feat.llm_model || "--" },
      {
        label: "群聊场控模型",
        val: feat.director_model || d.director_model || "常驻",
      },
      {
        label: "视觉识图模型",
        val: feat.vision_enabled ? feat.vision_model || "已启用" : "已关闭",
      },
      { label: "Jev 门控模式", val: formatEnumLabel(feat.jev_mode || "off") },
    ];
    for (const m of models) {
      const box = document.createElement("div");
      box.className = "overview-model-item";
      const lbl = document.createElement("span");
      lbl.className = "overview-model-label";
      lbl.textContent = m.label;
      const val = document.createElement("span");
      val.className = "overview-model-val mono";
      val.textContent = m.val;
      val.title = m.val;
      box.append(lbl, val);
      modelGrid.appendChild(box);
    }

    const pillGrid = document.createElement("div");
    pillGrid.className = "feature-pill-grid";
    for (const item of OVERVIEW_FEATURE_ITEMS) {
      const enabled = item.alwaysOn ? true : Boolean(feat[item.key]);
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = `feature-pill ${enabled ? "feature-pill-on" : "feature-pill-off"}`;
      pill.setAttribute("data-jump-settings", item.section);
      pill.title = `点击前往「${item.label}」设置`;
      const dot = document.createElement("span");
      dot.className = "feature-pill-dot";
      dot.setAttribute("aria-hidden", "true");
      const text = document.createElement("span");
      text.textContent = `${item.label} · ${item.alwaysOn ? "常驻" : enabled ? "开" : "关"}`;
      pill.append(dot, text);
      pillGrid.appendChild(pill);
    }

    els.overviewFeatures.append(head, modelGrid, pillGrid);
  }
}

const NAPCAT_PHASE_LABELS = {
  ready: "已就绪（在线）",
  waiting_qrcode: "等待扫码登录",
  qrcode_scanned: "已扫码，请在手机 QQ 确认",
  reconnecting: "正在重连中",
  initializing: "正在初始化中",
  offline: "账号已离线",
  quick_login: "正在快速登录",
};

function stopNapcatPolling() {
  if (state.napcatPollTimer !== null) {
    window.clearInterval(state.napcatPollTimer);
    state.napcatPollTimer = null;
  }
}

function revokeNapcatQrBlob() {
  if (state.napcatQrBlobUrl) {
    URL.revokeObjectURL(state.napcatQrBlobUrl);
    state.napcatQrBlobUrl = null;
  }
  state.napcatQrUrlKey = "";
}

function syncNapcatPolling() {
  const status = state.napcatStatus;
  const login = status && status.login_status ? status.login_status : null;
  const shouldPoll =
    state.activePage === "overview" &&
    Boolean(status && status.webui_configured && status.webui_reachable) &&
    Boolean(!login || !login.isLogin || login.isOffline);

  if (shouldPoll) {
    if (state.napcatPollTimer === null) {
      state.napcatPollTimer = window.setInterval(() => {
        if (state.activePage !== "overview") {
          stopNapcatPolling();
          return;
        }
        void loadNapcatStatus({ silent: true });
      }, 3000);
    }
  } else {
    stopNapcatPolling();
  }
}

async function loadNapcatQrImage(imgEl, qrKey) {
  if (!imgEl) return;
  const reqSeq = ++state.napcatQrReqSeq;
  const headers = new Headers();
  const token = getAuthToken();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  try {
    const resp = await fetch(`/api/napcat/qrcode/image?t=${Date.now()}`, {
      headers,
      cache: "no-store",
    });
    if (!resp.ok) return;
    const blob = await resp.blob();
    const objUrl = URL.createObjectURL(blob);
    const login = state.napcatStatus && state.napcatStatus.login_status;
    const isLoggedIn = Boolean(login && login.isLogin && !login.isOffline);
    if (
      reqSeq !== state.napcatQrReqSeq ||
      !imgEl.isConnected ||
      state.activePage !== "overview" ||
      isLoggedIn ||
      getAuthToken() !== token
    ) {
      URL.revokeObjectURL(objUrl);
      return;
    }
    revokeNapcatQrBlob();
    state.napcatQrBlobUrl = objUrl;
    state.napcatQrUrlKey = qrKey;
    imgEl.src = objUrl;
  } catch {
    // Ignore transient image fetch errors; next poll will retry.
  }
}

function formatNapcatPhase(phase, isLogin, isOffline) {
  const key = String(phase || "").trim().toLowerCase();
  if (key && NAPCAT_PHASE_LABELS[key]) return NAPCAT_PHASE_LABELS[key];
  if (isLogin && !isOffline) return "已登录（在线）";
  if (isOffline) return "账号已离线";
  return key || "未登录";
}

function mkNcEl(tag, className = "", text = "") {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text) el.textContent = text;
  return el;
}

function mkNcBtn(label, cls, disabled, onClick) {
  const btn = mkNcEl("button", cls, label);
  btn.type = "button";
  btn.disabled = Boolean(disabled);
  if (onClick) btn.addEventListener("click", onClick);
  return btn;
}

function renderNapcatCard() {
  const container = els.overviewNapcatCard;
  if (!container) return;
  container.textContent = "";

  const status = state.napcatStatus;
  const head = mkNcEl("div", "overview-panel-head");
  const actions = mkNcEl("div", "napcat-head-actions");
  actions.append(
    mkNcBtn(state.napcatLoading ? "刷新中..." : "刷新状态", "btn btn-secondary btn-sm", state.napcatLoading || state.napcatBusy, () => void loadNapcatStatus({ forceQrReload: true })),
    mkNcBtn("手动重连 WS", "btn btn-secondary btn-sm", state.napcatBusy, () => void handleNapcatReconnect())
  );
  head.append(mkNcEl("h3", "overview-panel-title", "QQ 账号与 NapCat 连接管理"), actions);
  container.appendChild(head);

  if (!status) {
    container.appendChild(mkNcEl("div", "loading-state", "正在加载 QQ 账号与 NapCat 连接状态..."));
    return;
  }

  const conn = status.connection || {};
  const login = status.login_status || null;
  const info = status.login_info || null;

  const summaryGrid = mkNcEl("div", "napcat-summary-grid");
  const mkStat = (label, val, valCls = "napcat-stat-val") => {
    const item = mkNcEl("div", "napcat-stat-item");
    item.appendChild(mkNcEl("span", "napcat-stat-label", label));
    const v = mkNcEl("div", valCls);
    if (typeof val === "string") v.textContent = val;
    else v.appendChild(val);
    item.appendChild(v);
    return item;
  };
  const wsBadge = mkNcEl("span", conn.ws_connected ? "persona-badge badge-success" : "persona-badge persona-badge-warning", conn.ws_connected ? "已连接" : "未连接");
  const phaseText = !status.webui_configured ? "未配置 WebUI" : !status.webui_reachable ? "管理端不可达" : login ? formatNapcatPhase(login.loginPhase, login.isLogin, login.isOffline) : "未知";
  summaryGrid.append(
    mkStat("反向 WS 连接", wsBadge),
    mkStat("上次心跳", conn.heartbeat_age_sec != null ? `${conn.heartbeat_age_sec} 秒前` : "暂无心跳", "napcat-stat-val mono"),
    mkStat("自动重连", conn.auto_reconnect_enabled ? `已开启（已重试 ${conn.reconnect_attempts || 0} 次）` : "已关闭"),
    mkStat("NapCat 登录阶段", phaseText)
  );
  container.appendChild(summaryGrid);

  if (conn.last_error) container.appendChild(mkNcEl("div", "napcat-alert napcat-alert-warning", `连接看门狗提示：${conn.last_error}`));
  if (login && login.loginError) container.appendChild(mkNcEl("div", "napcat-alert napcat-alert-danger", `NapCat 登录错误：${login.loginError}`));

  if (!status.webui_configured) {
    const guide = mkNcEl("div", "napcat-account-row");
    const cfgBtn = mkNcBtn("去配置 NapCat 管理地址", "btn btn-primary btn-sm", false, null);
    cfgBtn.setAttribute("data-jump-settings", "napcat");
    cfgBtn.setAttribute("data-focus-field", "napcat.webui_url");
    guide.append(mkNcEl("div", "napcat-account-sub", "尚未配置 NapCat WebUI 管理地址（napcat.webui_url）。配置后可直接在此扫码登录、快速切号与重启 NapCat。"), cfgBtn);
    container.appendChild(guide);
    return;
  }
  if (!status.webui_reachable) {
    const errText = status.webui_error || "连接失败或 Token 鉴权失败";
    const isAuthErr = /鉴权|token|unauthorized|401/i.test(errText);
    const guide = mkNcEl("div", "napcat-account-row napcat-unreachable-row");
    const textWrap = mkNcEl("div", "napcat-account-meta");
    textWrap.append(
      mkNcEl("div", "napcat-alert napcat-alert-danger", `无法连接 NapCat WebUI：${errText}`),
      mkNcEl(
        "div",
        "napcat-account-sub",
        isAuthErr
          ? "NapCat WebUI 登录令牌鉴权未通过；请前往「系统设置 → NapCat 适配」填写正确的 WebUI Token（保存后立即生效，无需重启）。"
          : "默认会尝试连接 http://127.0.0.1:6099；若 NapCat 未启动、端口不同或需要 Token 鉴权，请前往「系统设置 → NapCat 适配」修改（保存后立即生效，无需重启）。"
      )
    );
    const cfgBtn = mkNcBtn("去配置 NapCat 地址/Token", "btn btn-primary btn-sm", false, null);
    cfgBtn.setAttribute("data-jump-settings", "napcat");
    cfgBtn.setAttribute("data-focus-field", isAuthErr ? "napcat.webui_token" : "napcat.webui_url");
    guide.append(textWrap, cfgBtn);
    container.appendChild(guide);
    return;
  }

  const mkProfile = (uin, nick, subText) => {
    const profile = mkNcEl("div", "napcat-account-profile");
    if (uin) {
      const avatar = mkNcEl("img", "napcat-avatar");
      avatar.alt = nick;
      bindAvatarImgSrc(avatar, "user", uin);
      profile.appendChild(avatar);
    }
    const meta = mkNcEl("div", "napcat-account-meta");
    meta.append(mkNcEl("span", "napcat-account-nick", nick), mkNcEl("span", "napcat-account-sub mono", subText));
    profile.appendChild(meta);
    return profile;
  };

  if (login && login.isLogin && !login.isOffline) {
    revokeNapcatQrBlob();
    state.napcatQrStuck = false;
    state.napcatQrStuckMessage = "";
    const uin = String((info && info.uin) || conn.self_id || "").trim();
    const nick = String((info && info.nick) || "").trim() || (uin ? `QQ ${uin}` : "已登录账号");
    const sub = uin ? `QQ: ${uin}${status.auto_login_qq ? ` · 自动登录: ${status.auto_login_qq}` : ""}` : "当前账号在线";
    const accRow = mkNcEl("div", "napcat-account-row");
    accRow.append(mkProfile(uin, nick, sub), mkNcEl("span", "persona-badge badge-success", "QQ 在线"));
    container.appendChild(accRow);
  } else {
    const loginGrid = mkNcEl("div", "napcat-login-grid");
    const qrBox = mkNcEl("div", "napcat-qr-box");
    const qrUrl = String((login && login.qrcodeurl) || "").trim();
    const qrAgeSec =
      typeof status.qr_age_sec === "number"
        ? status.qr_age_sec
        : login && typeof login.qr_age_sec === "number"
          ? login.qr_age_sec
          : null;
    const qrPossiblyStale = Boolean(
      status.qr_possibly_stale || (login && login.qr_possibly_stale)
    );
    if (qrUrl) {
      const qrImg = mkNcEl("img", "napcat-qr-img");
      qrImg.alt = "QQ 扫码登录二维码";
      if (state.napcatQrBlobUrl && state.napcatQrUrlKey === qrUrl) qrImg.src = state.napcatQrBlobUrl;
      else void loadNapcatQrImage(qrImg, qrUrl);
      qrBox.appendChild(qrImg);
    } else {
      qrBox.appendChild(mkNcEl("div", "napcat-qr-placeholder", "暂无二维码，请点击下方“刷新二维码”获取。"));
    }
    if (qrUrl && qrAgeSec !== null) {
      const qrAgeHint = mkNcEl(
        "div",
        qrPossiblyStale ? "napcat-qr-age-hint napcat-qr-age-stale" : "napcat-qr-age-hint"
      );
      qrAgeHint.id = "napcat-qr-age-hint";
      if (qrPossiblyStale) {
        const mins = Math.max(1, Math.floor(qrAgeSec / 60));
        qrAgeHint.textContent = `当前二维码已停留 ${mins} 分钟，可能已过期；若刷新无变化请点击「切号 / 重启 NapCat」重置会话`;
      } else {
        qrAgeHint.textContent =
          qrAgeSec < 60
            ? "当前二维码为最新获取"
            : `当前二维码已停留 ${Math.floor(qrAgeSec / 60)} 分钟`;
      }
      qrBox.appendChild(qrAgeHint);
    }
    qrBox.append(
      mkNcEl("div", "napcat-account-sub", login && login.qrLoginAccepted ? "已扫码，请在手机 QQ 上点击确认登录（每 3 秒自动刷新）" : "请使用手机 QQ 扫描上方二维码登录（每 3 秒自动检测登录态）"),
      mkNcBtn("刷新二维码", "btn btn-primary btn-sm", state.napcatBusy, () => void handleNapcatRefreshQr())
    );
    if (state.napcatQrStuck) {
      const stuckBox = mkNcEl("div", "napcat-qr-stuck-box");
      stuckBox.id = "napcat-qr-stuck-box";
      stuckBox.append(
        mkNcEl(
          "div",
          "napcat-qr-stuck-text",
          state.napcatQrStuckMessage || "检测到 NapCat 登录通道未返回新二维码（可能已卡死）。"
        ),
        (() => {
          const resetBtn = mkNcBtn(
            "检测到登录通道卡死 — 一键重置 NapCat 会话",
            "btn btn-sm napcat-qr-stuck-btn",
            state.napcatBusy,
            () => void handleNapcatResetStuckSession()
          );
          resetBtn.id = "napcat-qr-stuck-restart-btn";
          return resetBtn;
        })()
      );
      qrBox.appendChild(stuckBox);
    }
    loginGrid.appendChild(qrBox);

    const quickWrap = mkNcEl("div", "napcat-quick-list");
    quickWrap.appendChild(mkNcEl("div", "napcat-stat-label", "可快速登录账号"));
    const accounts = Array.isArray(status.quick_login_list) ? status.quick_login_list : [];
    if (accounts.length === 0) {
      quickWrap.appendChild(mkNcEl("div", "napcat-alert", "暂无可快速登录的历史 QQ 账号，请使用左侧二维码扫码登录。"));
    } else {
      for (const acc of accounts) {
        const row = mkNcEl("div", "napcat-quick-item");
        row.append(
          mkProfile(acc.uin, acc.nickName || `QQ ${acc.uin}`, acc.isAutoLogin ? `${acc.uin} · 自动登录` : acc.uin),
          mkNcBtn("快速登录", "btn btn-secondary btn-sm", state.napcatBusy, () => void handleNapcatQuickLogin(acc.uin))
        );
        quickWrap.appendChild(row);
      }
    }
    loginGrid.appendChild(quickWrap);
    container.appendChild(loginGrid);
  }

  const restartRow = mkNcEl("div", "napcat-restart-row");
  const clearLabel = mkNcEl("label", "napcat-checkbox-label");
  const clearCheck = document.createElement("input");
  clearCheck.type = "checkbox";
  clearCheck.checked = state.napcatClearAutoLoginOnRestart;
  clearCheck.addEventListener("change", () => { state.napcatClearAutoLoginOnRestart = clearCheck.checked; });
  clearLabel.append(clearCheck, mkNcEl("span", "", "重启时清空自动登录 QQ（用于扫码切换新账号）"));
  restartRow.append(clearLabel, mkNcBtn("切号 / 重启 NapCat", "btn btn-danger btn-sm", state.napcatBusy, () => void handleNapcatRestart()));
  container.appendChild(restartRow);
}

async function loadNapcatStatus(options = {}) {
  const silent = Boolean(options.silent);
  const forceQrReload = Boolean(options.forceQrReload);
  if (silent && state.napcatStatusInFlight) {
    return;
  }
  state.napcatStatusInFlight = true;
  if (!silent) {
    state.napcatLoading = true;
    renderNapcatCard();
  }
  let shouldRender = !silent;
  try {
    const res = await apiFetch("/api/napcat/status");
    const data = res.data || {};
    if (res.status === 401) {
      stopAllPolling();
      if (!silent) openAuthModal("请输入访问令牌以查看 NapCat 状态。");
      return;
    }
    if (!res.ok) {
      if (!silent) showToast(data.detail || "获取 NapCat 状态失败。", "danger");
      return;
    }
    if (forceQrReload) {
      revokeNapcatQrBlob();
    }
    const prevQrUrl = String(
      (state.napcatStatus &&
        state.napcatStatus.login_status &&
        state.napcatStatus.login_status.qrcodeurl) ||
        ""
    ).trim();
    const nextQrUrl = String(
      (data.login_status && data.login_status.qrcodeurl) || ""
    ).trim();
    if (
      (nextQrUrl && nextQrUrl !== prevQrUrl) ||
      (data.login_status &&
        data.login_status.isLogin &&
        !data.login_status.isOffline)
    ) {
      state.napcatQrStuck = false;
      state.napcatQrStuckMessage = "";
    }
    state.napcatStatus = data;
    if (typeof data.dry_run === "boolean") {
      syncDryRunState(
        data.dry_run,
        Array.isArray(data.dry_run_groups) ? data.dry_run_groups : state.dryRunGroups,
        data.dry_run_overrides !== undefined
          ? data.dry_run_overrides
          : state.dryRunOverrides
      );
    }
    shouldRender = true;
    syncNapcatPolling();
  } catch (err) {
    if (!silent) {
      showToast(
        `获取 NapCat 状态失败：${err instanceof Error ? err.message : String(err)}`,
        "danger"
      );
    }
  } finally {
    state.napcatStatusInFlight = false;
    if (!silent) {
      state.napcatLoading = false;
    }
    if (shouldRender) {
      renderNapcatCard();
    }
  }
}

async function runNapcatAction(fn) {
  state.napcatBusy = true;
  renderNapcatCard();
  try {
    await fn();
  } finally {
    state.napcatBusy = false;
    renderNapcatCard();
  }
}

async function handleNapcatRefreshQr() {
  await runNapcatAction(async () => {
    const res = await apiFetch("/api/napcat/qrcode/refresh", { method: "POST" });
    const data = res.data || {};
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok || data.ok !== true) {
      const errMsg =
        data.error || data.detail || "刷新二维码失败，请稍后重试或重启 NapCat。";
      if (
        res.status === 409 ||
        data.stale_unchanged === true ||
        data.can_restart === true
      ) {
        state.napcatQrStuck = true;
        state.napcatQrStuckMessage = errMsg;
      }
      showToast(
        errMsg,
        res.status === 409 || data.stale_unchanged ? "warning" : "danger"
      );
      return;
    }
    state.napcatQrStuck = false;
    state.napcatQrStuckMessage = "";
    revokeNapcatQrBlob();
    showToast(
      data.restarted
        ? data.message || "NapCat 正在重启重置登录会话，请稍候..."
        : data.restarting
          ? "NapCat 正在重启生成新二维码，请稍候..."
          : "已刷新登录二维码。",
      "success"
    );
    await loadNapcatStatus({ forceQrReload: true });
  });
}

async function handleNapcatResetStuckSession() {
  await runNapcatAction(async () => {
    const res = await apiFetch("/api/napcat/restart", {
      method: "POST",
      body: JSON.stringify({ clear_auto_login: false }),
    });
    const data = res.data || {};
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok) {
      showToast(data.error || data.detail || "重置 NapCat 会话失败。", "danger");
      return;
    }
    state.napcatQrStuck = false;
    state.napcatQrStuckMessage = "";
    revokeNapcatQrBlob();
    showToast(
      "已触发 NapCat 重启以重置扫码会话（保留自动登录配置），请稍候数秒等待新二维码。",
      "success"
    );
    await loadNapcatStatus({ forceQrReload: true });
  });
}

async function handleNapcatQuickLogin(uin) {
  await runNapcatAction(async () => {
    const res = await apiFetch("/api/napcat/quick-login", {
      method: "POST",
      body: JSON.stringify({ uin }),
    });
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok) return showToast((res.data && res.data.detail) || "快速登录请求失败。", "danger");
    showToast(`已触发 QQ ${uin} 快速登录，正在等待上线...`, "success");
    await loadNapcatStatus();
  });
}

async function handleNapcatReconnect() {
  await runNapcatAction(async () => {
    const res = await apiFetch("/api/napcat/reconnect", {
      method: "POST",
      body: JSON.stringify({ reset_quick_login: true }),
    });
    const data = res.data || {};
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok) return showToast(data.detail || "手动重连失败。", "danger");
    showToast(
      data.ok
        ? `已触发重连（断开旧连接 ${data.kicked || 0} 条，状态：${data.health_result || "ok"}）。`
        : data.detail || "当前无运行中的 NapCat 适配器。",
      data.ok ? "success" : "info"
    );
    await loadNapcatStatus();
  });
}

async function handleNapcatRestart() {
  const clearAuto = state.napcatClearAutoLoginOnRestart;
  const msg = clearAuto
    ? "确定要清空自动登录 QQ 并重启 NapCat 吗？重启后可扫码登录新账号。"
    : "确定要重启 NapCat 吗？重启期间机器人将短暂离线。";
  if (!window.confirm(msg)) return;
  await runNapcatAction(async () => {
    const res = await apiFetch("/api/napcat/restart", {
      method: "POST",
      body: JSON.stringify(clearAuto ? { auto_login_uin: "" } : {}),
    });
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok) return showToast((res.data && res.data.detail) || "重启 NapCat 失败。", "danger");
    state.napcatQrStuck = false;
    state.napcatQrStuckMessage = "";
    revokeNapcatQrBlob();
    showToast("已发送重启 NapCat 指令，正在等待重新上线...", "success");
    await loadNapcatStatus({ forceQrReload: true });
  });
}

function normalizeDryRunOverrides(raw) {
  const out = {};
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return out;
  for (const [k, v] of Object.entries(raw)) {
    const key = String(k || "").trim();
    if (key && typeof v === "boolean") {
      out[key] = v;
    }
  }
  return out;
}

function getSessionKeyForChat(sess) {
  if (!sess) return "";
  const rawSk = String(sess.session_key || "").trim();
  if (rawSk.startsWith("group:") || rawSk.startsWith("private:")) {
    return rawSk;
  }
  if (sess.chat_type === "group" && String(sess.group_id || "").trim()) {
    return `group:${String(sess.group_id).trim()}`;
  }
  if (String(sess.user_id || "").trim()) {
    return `private:${String(sess.user_id).trim()}`;
  }
  return "";
}

function getSessionDryRunInfo(sess) {
  const sk = getSessionKeyForChat(sess);
  const isGroup = Boolean(
    sess && (sess.chat_type === "group" || sk.startsWith("group:"))
  );
  const gid = isGroup
    ? String(sess?.group_id || (sk.startsWith("group:") ? sk.slice(6) : "")).trim()
    : "";
  const globalActive = Boolean(state.dryRun);
  const overrides = state.dryRunOverrides || {};
  const hasOverride =
    Boolean(sk) &&
    Object.prototype.hasOwnProperty.call(overrides, sk) &&
    typeof overrides[sk] === "boolean";
  const overrideVal = hasOverride ? overrides[sk] : null;
  const groupSet = new Set(
    Array.isArray(state.dryRunGroups) ? state.dryRunGroups : []
  );
  const legacyGroupDry = Boolean(isGroup && gid && groupSet.has(gid));

  let isDryRun = false;
  if (overrideVal !== null) {
    isDryRun = overrideVal;
  } else if (globalActive) {
    isDryRun = true;
  } else if (legacyGroupDry) {
    isDryRun = true;
  }

  return {
    sessionKey: sk,
    isGroup,
    gid,
    globalActive,
    overrideVal,
    legacyGroupDry,
    isDryRun,
  };
}

function renderGroupDryRunToggle() {
  const btn = els.chatGroupDryRunToggle;
  const hint = els.chatPrivateDryRunHint;
  const sess = state.chatActiveSession;
  renderChatSessionModeControl();
  if (!btn) return;
  if (document.getElementById("chat-session-mode-control")) {
    btn.classList.add("hidden");
    if (hint) hint.classList.add("hidden");
    return;
  }

  if (state.chatReplayRunId) {
    btn.classList.add("hidden");
    if (hint) hint.classList.add("hidden");
    return;
  }

  if (!sess) {
    btn.classList.add("hidden");
    if (hint) hint.classList.add("hidden");
    return;
  }

  const info = getSessionDryRunInfo(sess);
  if (!info.sessionKey) {
    btn.classList.add("hidden");
    if (hint) hint.classList.add("hidden");
    return;
  }

  if (hint) hint.classList.add("hidden");
  btn.classList.remove("hidden");

  const scopeLabel = info.isGroup ? "本群" : "本私聊";
  const lbl = btn.querySelector(".dry-run-label");

  btn.classList.remove(
    "dry-run-global-override",
    "dry-run-group-active",
    "dry-run-session-live",
    "dry-run-session-follow-dry"
  );
  btn.disabled = Boolean(state.dryRunPending);

  if (info.globalActive) {
    if (!info.isDryRun) {
      btn.classList.add("dry-run-session-live");
      btn.setAttribute("aria-pressed", "false");
      btn.title = `${scopeLabel}已单独放行实盘真发（覆盖全局静默），点击恢复跟随全局静默`;
      if (lbl) lbl.textContent = `${scopeLabel}：实盘真发`;
    } else {
      btn.classList.add("dry-run-session-follow-dry");
      btn.setAttribute("aria-pressed", "true");
      btn.title = `全局 Dry-Run 生效中，点击可为${scopeLabel}单独放行实盘真发`;
      if (lbl) lbl.textContent = `${scopeLabel}：静默（跟全局）`;
    }
    return;
  }

  if (info.isDryRun) {
    btn.classList.add("dry-run-group-active");
    btn.setAttribute("aria-pressed", "true");
    btn.title = `${scopeLabel}已单独开启静默测试（仅记录落库不发往 QQ），点击恢复跟随全局实盘`;
    if (lbl) lbl.textContent = `${scopeLabel}：静默测试`;
  } else {
    btn.setAttribute("aria-pressed", "false");
    btn.title = `${scopeLabel}跟随全局实盘发送，点击可单独开启静默测试`;
    if (lbl) lbl.textContent = `${scopeLabel}：实盘（跟全局）`;
  }
}

function renderDryRunToggles() {
  const active = Boolean(state.dryRun);
  const overrides = state.dryRunOverrides || {};
  const legacyGroups = Array.isArray(state.dryRunGroups) ? state.dryRunGroups : [];

  let liveOverrideCount = 0;
  const drySessionKeys = new Set();
  for (const [k, v] of Object.entries(overrides)) {
    if (v === false) {
      liveOverrideCount += 1;
    } else if (v === true) {
      drySessionKeys.add(k);
    }
  }
  for (const g of legacyGroups) {
    const gk = `group:${g}`;
    if (overrides[gk] !== false) {
      drySessionKeys.add(gk);
    }
  }
  const drySessionCount = drySessionKeys.size;

  const overviewLabel = active
    ? liveOverrideCount > 0
      ? `全局 Dry-Run：静默中（${liveOverrideCount}会话实盘）`
      : "全局 Dry-Run：全局静默中（仅记录不发 QQ）"
    : drySessionCount > 0
      ? `全局 Dry-Run：关闭（+${drySessionCount}静默）`
      : "全局 Dry-Run：关闭";
  const chatGlobalLabel = active
    ? liveOverrideCount > 0
      ? `全局 Dry-Run：静默中（${liveOverrideCount}会话实盘）`
      : "全局 Dry-Run：静默中"
    : drySessionCount > 0
      ? `全局 Dry-Run：关（+${drySessionCount}静默）`
      : "全局 Dry-Run：关";
  const globalTitle = active
    ? liveOverrideCount > 0
      ? `全局 Dry-Run 静默中（另有 ${liveOverrideCount} 个会话已单独放行实盘），点击关闭全局静默`
      : "全局 Dry-Run 静默中：所有未豁免会话均不发往 QQ，点击恢复正常发送"
    : drySessionCount > 0
      ? `全局 Dry-Run 已关闭（另有 ${drySessionCount} 个会话单独静默），点击开启全局静默`
      : "切换全局静默测试模式（开启后拦截未豁免会话的 QQ 发送，仅记录落库与调试）";

  const pairs = [
    [els.overviewDryRunToggle, overviewLabel],
    [els.chatDryRunToggle, chatGlobalLabel],
  ];
  for (const [btn, labelText] of pairs) {
    if (!btn) continue;
    btn.classList.toggle("dry-run-active", active);
    btn.classList.toggle("dry-run-group-only", !active && drySessionCount > 0);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
    btn.disabled = Boolean(state.dryRunPending);
    btn.title = globalTitle;
    const lbl = btn.querySelector(".dry-run-label");
    if (lbl) lbl.textContent = labelText;
  }
  renderGroupDryRunToggle();
}

function syncChatSessionsDryRunFlags() {
  const dryCtx = {
    dryRun: Boolean(state.dryRun),
    dryRunGroups: state.dryRunGroups,
    dryRunOverrides: state.dryRunOverrides,
  };
  if (Array.isArray(state.chatSessions)) {
    for (const sess of state.chatSessions) {
      applyGlobalDryRunToSessionItem(sess, dryCtx);
    }
    state.chatSessionsSignature = buildChatSessionsSignature(state.chatSessions);
  }
  if (state.chatActiveSession) {
    applyGlobalDryRunToSessionItem(state.chatActiveSession, dryCtx);
  }
  if (typeof sessionPolicyState !== "undefined") {
    sessionPolicyState.globalMeta = {
      ...(sessionPolicyState.globalMeta || {}),
      dry_run: Boolean(state.dryRun),
    };
    if (Array.isArray(sessionPolicyState.sessions)) {
      for (const item of sessionPolicyState.sessions) {
        applyGlobalDryRunToSessionItem(item, dryCtx);
      }
    }
  }
  renderChatSessionList();
  renderActiveChatHeader();
  if (typeof sessionPolicyState !== "undefined" && sessionPolicyState.open) {
    renderSessionPolicyModal();
  }
}

function syncDryRunState(dryRun, dryRunGroups, dryRunOverrides) {
  state.dryRunLoaded = true;
  state.dryRun = Boolean(dryRun);
  if (Array.isArray(dryRunGroups)) {
    state.dryRunGroups = dryRunGroups.map((x) => String(x).trim()).filter(Boolean);
  }
  if (dryRunOverrides && typeof dryRunOverrides === "object" && !Array.isArray(dryRunOverrides)) {
    state.dryRunOverrides = normalizeDryRunOverrides(dryRunOverrides);
  }
  if (typeof sessionPolicyState !== "undefined") {
    sessionPolicyState.globalMeta = {
      ...(sessionPolicyState.globalMeta || {}),
      dry_run: Boolean(state.dryRun),
    };
  }
  renderDryRunToggles();
}

function applyDryRunResponse(res, { silent = true } = {}) {
  if (!res || res.__error) return false;
  if (res.status === 401) {
    if (!silent) openAuthModal("访问令牌无效，请重新输入。");
    return false;
  }
  if (!res.ok || !res.data) return false;
  if (typeof res.data.dry_run === "boolean") {
    syncDryRunState(
      res.data.dry_run,
      Array.isArray(res.data.dry_run_groups)
        ? res.data.dry_run_groups
        : state.dryRunGroups,
      res.data.dry_run_overrides !== undefined
        ? res.data.dry_run_overrides
        : state.dryRunOverrides
    );
    return true;
  }
  return false;
}

async function loadDryRunStatus({ silent = true, prefetchedRes = null } = {}) {
  try {
    const res = prefetchedRes || (await apiFetch("/api/napcat/dry-run"));
    const applied = applyDryRunResponse(res, { silent });
    if (applied && state.activePage === "chats" && !state.chatReplayRunId) {
      syncChatSessionsDryRunFlags();
    }
    return applied;
  } catch {
    return false;
  }
}

function syncConfigDryRun(dryRun, dryRunGroups, dryRunOverrides) {
  const normOverrides =
    dryRunOverrides && typeof dryRunOverrides === "object" && !Array.isArray(dryRunOverrides)
      ? normalizeDryRunOverrides(dryRunOverrides)
      : null;
  for (const cfg of [state.savedConfig, state.draftConfig]) {
    if (cfg && typeof cfg === "object") {
      if (!cfg.napcat || typeof cfg.napcat !== "object") cfg.napcat = {};
      cfg.napcat.dry_run = Boolean(dryRun);
      if (Array.isArray(dryRunGroups)) {
        cfg.napcat.dry_run_groups = [...dryRunGroups];
      }
      if (normOverrides !== null) {
        cfg.napcat.dry_run_overrides = { ...normOverrides };
      }
    }
  }
  if (els.rawEditor) {
    if (state.draftConfig && !state.dirty) {
      els.rawEditor.value = JSON.stringify(state.draftConfig, null, 2);
    } else if (els.rawEditor.value && els.rawEditor.value.trim()) {
      try {
        const parsedRaw = JSON.parse(els.rawEditor.value);
        if (parsedRaw && typeof parsedRaw === "object" && !Array.isArray(parsedRaw)) {
          if (!parsedRaw.napcat || typeof parsedRaw.napcat !== "object") {
            parsedRaw.napcat = {};
          }
          parsedRaw.napcat.dry_run = Boolean(dryRun);
          if (Array.isArray(dryRunGroups)) {
            parsedRaw.napcat.dry_run_groups = [...dryRunGroups];
          }
          if (normOverrides !== null) {
            parsedRaw.napcat.dry_run_overrides = { ...normOverrides };
          }
          els.rawEditor.value = JSON.stringify(parsedRaw, null, 2);
        }
      } catch {
        // Leave user's in-progress invalid raw JSON untouched.
      }
    }
  }
  if (
    state.activePage === "settings" &&
    state.settingsSubMode === "visual" &&
    state.activeSection === "napcat"
  ) {
    renderForm();
  }
}

async function handleToggleDryRun() {
  if (state.dryRunPending) return;
  const prevDryRun = Boolean(state.dryRun);
  const nextDryRun = !prevDryRun;
  state.dryRunPending = true;
  renderDryRunToggles();
  try {
    const res = await apiFetch("/api/napcat/dry-run", {
      method: "POST",
      body: JSON.stringify({ dry_run: nextDryRun }),
    });
    if (res.status === 401) {
      openAuthModal("访问令牌无效，请重新输入。");
      syncDryRunState(prevDryRun, state.dryRunGroups, state.dryRunOverrides);
      return;
    }
    if (!res.ok || !res.data?.ok) {
      syncDryRunState(prevDryRun, state.dryRunGroups, state.dryRunOverrides);
      showToast(res.data?.detail || "切换静默测试模式失败。", "danger");
      return;
    }
    const confirmed = Boolean(res.data.dry_run);
    const groups = Array.isArray(res.data.dry_run_groups)
      ? res.data.dry_run_groups
      : state.dryRunGroups;
    const overrides =
      res.data.dry_run_overrides !== undefined
        ? res.data.dry_run_overrides
        : state.dryRunOverrides;
    syncDryRunState(confirmed, groups, overrides);
    syncConfigDryRun(confirmed, state.dryRunGroups, state.dryRunOverrides);
    syncChatSessionsDryRunFlags();
    showToast(
      confirmed
        ? "已开启全局静默测试（Dry-Run）：未豁免会话将拦截 QQ 发消息并立即生效。"
        : "已关闭全局静默测试（Dry-Run）：未单独静默的会话已恢复正常 QQ 发消息并立即生效。",
      confirmed ? "warning" : "success"
    );
  } catch (err) {
    syncDryRunState(prevDryRun, state.dryRunGroups, state.dryRunOverrides);
    showToast(
      `切换静默测试模式失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.dryRunPending = false;
    renderDryRunToggles();
  }
}

// Per-session bidirectional dry-run override toggle (supersedes legacy group_dry_run).
async function handleToggleGroupDryRun() {
  if (state.dryRunPending) return;
  const sess = state.chatActiveSession;
  if (!sess) return;
  const info = getSessionDryRunInfo(sess);
  if (!info.sessionKey) return;

  const prevDryRun = Boolean(state.dryRun);
  const prevGroups = [
    ...(Array.isArray(state.dryRunGroups) ? state.dryRunGroups : []),
  ];
  const prevOverrides = { ...(state.dryRunOverrides || {}) };

  let nextOverride;
  if (info.globalActive) {
    // Global dry-run ON: toggle between explicit live (false) and follow global (null).
    nextOverride = info.isDryRun ? false : null;
  } else {
    // Global dry-run OFF: toggle between explicit dry-run (true) and follow global (null).
    nextOverride = info.isDryRun ? null : true;
  }

  state.dryRunPending = true;
  renderDryRunToggles();
  try {
    const res = await apiFetch("/api/napcat/dry-run", {
      method: "POST",
      body: JSON.stringify({
        session_key: info.sessionKey,
        override: nextOverride,
      }),
    });
    if (res.status === 401) {
      openAuthModal("访问令牌无效，请重新输入。");
      syncDryRunState(prevDryRun, prevGroups, prevOverrides);
      return;
    }
    if (!res.ok || !res.data?.ok) {
      syncDryRunState(prevDryRun, prevGroups, prevOverrides);
      showToast(res.data?.detail || "切换会话静默覆盖状态失败。", "danger");
      return;
    }
    const confirmed = Boolean(res.data.dry_run);
    const groups = Array.isArray(res.data.dry_run_groups)
      ? res.data.dry_run_groups
      : prevGroups;
    const overrides =
      res.data.dry_run_overrides !== undefined
        ? res.data.dry_run_overrides
        : prevOverrides;
    syncDryRunState(confirmed, groups, overrides);
    syncConfigDryRun(confirmed, state.dryRunGroups, state.dryRunOverrides);
    syncChatSessionsDryRunFlags();

    const scopeLabel = info.isGroup ? `群 ${info.gid}` : `私聊 ${info.sessionKey.slice(8)}`;
    const afterInfo = getSessionDryRunInfo(sess);
    if (confirmed) {
      showToast(
        !afterInfo.isDryRun
          ? `已为 ${scopeLabel} 单独放行实盘真发（覆盖全局静默）并立即生效。`
          : `已恢复 ${scopeLabel} 跟随全局静默测试。`,
        !afterInfo.isDryRun ? "success" : "warning"
      );
    } else {
      showToast(
        afterInfo.isDryRun
          ? `已为 ${scopeLabel} 单独开启静默测试（仅记录落库，不发往 QQ）。`
          : `已恢复 ${scopeLabel} 跟随全局实盘发送。`,
        afterInfo.isDryRun ? "warning" : "success"
      );
    }
  } catch (err) {
    syncDryRunState(prevDryRun, prevGroups, prevOverrides);
    showToast(
      `切换会话静默覆盖状态失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.dryRunPending = false;
    renderDryRunToggles();
  }
}

function applyOverviewResponse(res, { silentAuth = false } = {}) {
  const data = res?.data || {};
  if (res?.status === 401) {
    if (!silentAuth) {
      openAuthModal("请输入访问令牌以查看系统概览。");
    }
    return false;
  }
  if (!res?.ok) {
    showToast(data.detail || "加载系统概览失败。", "danger");
    return false;
  }
  state.overviewData = data;
  state.overviewLoaded = true;
  if (typeof data.dry_run === "boolean") {
    syncDryRunState(
      data.dry_run,
      Array.isArray(data.dry_run_groups) ? data.dry_run_groups : state.dryRunGroups,
      data.dry_run_overrides !== undefined
        ? data.dry_run_overrides
        : state.dryRunOverrides
    );
  }
  renderOverview();
  void loadNapcatStatus();
  return true;
}

async function loadOverview(opts) {
  const prefetchedRes = opts?.prefetchedRes ?? null;
  try {
    let res;
    if (prefetchedRes && !prefetchedRes.__error) {
      res = prefetchedRes;
    } else if (prefetchedRes && prefetchedRes.__error) {
      throw prefetchedRes.__error;
    } else {
      res = await apiFetch("/api/overview");
    }
    applyOverviewResponse(res);
  } catch (err) {
    showToast(
      `加载系统概览失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  }
}

/* ---------- Multi-Model Usage Analytics ---------- */

function syncUsageFilterTabsDom() {
  if (els.usageWindowTabs) {
    for (const btn of els.usageWindowTabs.querySelectorAll("[data-usage-window]")) {
      const active = btn.getAttribute("data-usage-window") === state.usageWindow;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
  }
  if (els.usageKindTabs) {
    for (const btn of els.usageKindTabs.querySelectorAll("[data-usage-kind]")) {
      const active = btn.getAttribute("data-usage-kind") === state.usageKind;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
  }
  if (els.usageAgentTabs) {
    for (const btn of els.usageAgentTabs.querySelectorAll("[data-usage-agent]")) {
      const active = btn.getAttribute("data-usage-agent") === state.usageAgent;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
  }
  if (els.usageChartModeTabs) {
    for (const btn of els.usageChartModeTabs.querySelectorAll("[data-usage-chart-mode]")) {
      const active = btn.getAttribute("data-usage-chart-mode") === state.usageChartMode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
  }
  if (els.usagePersonaSelect) {
    els.usagePersonaSelect.value = state.usagePersona || "all";
  }
  if (els.usageSessionSelect) {
    els.usageSessionSelect.value = state.usageSession || "all";
  }
  if (typeof syncUsageSubviewDom === "function") {
    syncUsageSubviewDom();
  }
}

function makeUsageKindBadge(kind) {
  const key = String(kind || "").toLowerCase();
  const meta = USAGE_KIND_META[key] || {
    label: key ? key.toUpperCase() : "UNKNOWN",
    cls: "usage-kind-badge",
  };
  const span = document.createElement("span");
  span.className = meta.cls;
  span.textContent = meta.label;
  return span;
}

function applyCacheHitTierClass(el, rate) {
  const tier = classifyCacheHitTier(rate);
  if (tier === "high") el.classList.add("usage-cache-tier-high");
  else if (tier === "mid") el.classList.add("usage-cache-tier-mid");
  else if (tier === "low") el.classList.add("usage-cache-tier-low");
}

function buildUsageShareCell(numerator, denominator, color = "") {
  const td = document.createElement("td");
  td.className = "usage-share-cell";
  const ratio = denominator > 0 ? Math.min(1, Math.max(0, numerator / denominator)) : 0;
  const pct = (ratio * 100).toFixed(1);

  const wrap = document.createElement("div");
  wrap.className = "usage-share-wrap";
  const track = document.createElement("div");
  track.className = "usage-share-track";
  const fill = document.createElement("div");
  fill.className = "usage-share-fill";
  fill.style.width = `${pct}%`;
  if (color) fill.style.background = color;
  track.appendChild(fill);

  const pctEl = document.createElement("span");
  pctEl.className = "usage-share-pct mono";
  pctEl.textContent = `${pct}%`;
  wrap.append(track, pctEl);
  td.appendChild(wrap);
  return td;
}

function getUsagePersonaFilterValue(personaId) {
  const pid = String(personaId || "").trim();
  return pid ? pid : "__global__";
}

function getUsagePersonaScopeLabel(data) {
  const cur = state.usagePersona || "all";
  if (cur === "all") return "全部角色";
  if (cur === "__global__") return "全局后台 / 历史未归属";
  const avail = Array.isArray(data?.available_personas) ? data.available_personas : [];
  const hit = avail.find((p) => String(p?.persona_id || "") === cur);
  return hit?.persona_name || cur;
}

function syncUsagePersonaSelectOptions(data) {
  if (!els.usagePersonaSelect) return;
  const avail = Array.isArray(data?.available_personas) ? data.available_personas : [];
  els.usagePersonaSelect.textContent = "";

  const allOpt = document.createElement("option");
  allOpt.value = "all";
  allOpt.textContent = "全部角色";
  els.usagePersonaSelect.appendChild(allOpt);

  for (const item of avail) {
    const pid = String(item?.persona_id || "");
    const val = getUsagePersonaFilterValue(pid);
    const label = String(item?.persona_name || (pid || "全局后台 / 历史未归属"));
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = item?.has_usage ? label : `${label}（本期无消耗）`;
    els.usagePersonaSelect.appendChild(opt);
  }
  const desired = state.usagePersona || "all";
  const hasDesired = Array.from(els.usagePersonaSelect.options).some(
    (o) => o.value === desired
  );
  if (!hasDesired && desired !== "all") {
    const extraOpt = document.createElement("option");
    extraOpt.value = desired;
    extraOpt.textContent = desired === "__global__" ? "全局后台 / 历史未归属" : desired;
    els.usagePersonaSelect.appendChild(extraOpt);
  }
  els.usagePersonaSelect.value = desired;
}

function getUsageSessionFilterValue(sessionKey) {
  const sk = String(sessionKey || "").trim();
  return sk ? sk : "__global__";
}

function syncUsageSessionSelectOptions(data) {
  if (!els.usageSessionSelect) return;
  const avail = Array.isArray(data?.available_sessions) ? data.available_sessions : [];
  els.usageSessionSelect.textContent = "";

  const allOpt = document.createElement("option");
  allOpt.value = "all";
  allOpt.textContent = "全部会话";
  els.usageSessionSelect.appendChild(allOpt);

  for (const item of avail) {
    const sk = String(item?.session_key || "");
    const val = getUsageSessionFilterValue(sk);
    const label = String(item?.session_name || (sk || "全局 / 系统任务"));
    const opt = document.createElement("option");
    opt.value = val;
    const typeTag =
      item?.session_type === "group"
        ? "群"
        : item?.session_type === "private"
          ? "私"
          : "全局";
    if (!sk) {
      opt.textContent = label;
    } else if (item?.session_type === "group" && label.startsWith("群 ")) {
      opt.textContent = label;
    } else {
      opt.textContent = `[${typeTag}] ${label}`;
    }
    els.usageSessionSelect.appendChild(opt);
  }
  const desired = state.usageSession || "all";
  const hasDesired = Array.from(els.usageSessionSelect.options).some(
    (o) => o.value === desired
  );
  if (!hasDesired && desired !== "all") {
    const extraOpt = document.createElement("option");
    extraOpt.value = desired;
    extraOpt.textContent = desired === "__global__" ? "全局 / 系统任务" : desired;
    els.usageSessionSelect.appendChild(extraOpt);
  }
  els.usageSessionSelect.value = desired;
}

function syncUsageSubviewDom() {
  const cur = state.usageSubview || "overview";
  if (els.usageSubviewTabs) {
    for (const btn of els.usageSubviewTabs.querySelectorAll("[data-usage-subview]")) {
      const active = btn.getAttribute("data-usage-subview") === cur;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
  }
  const panes = [
    ["overview", els.usageSubviewOverview],
    ["sessions", els.usageSubviewSessions],
    ["models", els.usageSubviewModels],
  ];
  for (const [key, pane] of panes) {
    if (pane) pane.classList.toggle("hidden", key !== cur);
  }
}

function formatUsageRatioPct(ratio) {
  if (ratio === null || ratio === undefined || !Number.isFinite(Number(ratio))) {
    return "--";
  }
  return `${(Number(ratio) * 100).toFixed(1)}%`;
}

function renderUsageFunnel(data) {
  if (!els.usageFunnelBody) return;
  els.usageFunnelBody.textContent = "";
  if (els.usageFunnelBadges) els.usageFunnelBadges.textContent = "";

  const funnel = data?.funnel || null;
  if (!funnel) {
    const empty = document.createElement("div");
    empty.className = "usage-empty";
    empty.textContent = "暂无决策与品控漏斗数据。";
    els.usageFunnelBody.appendChild(empty);
    return;
  }

  const dirEval = Number(funnel.director_evaluated || 0);
  const dirReply = Number(funnel.director_replied || 0);
  const spkGen = Number(funnel.speaker_generated || 0);
  const spkNoReply = Number(funnel.speaker_no_reply || 0);
  const critTrig = Number(funnel.critic_triggered || 0);
  const critPass = Number(funnel.critic_passed || 0);
  const critDrop = Number(funnel.critic_dropped || 0);
  const delivered = Number(funnel.delivered || 0);
  const stickerDeliv = Number(funnel.sticker_delivered || 0);

  if (els.usageFunnelBadges) {
    els.usageFunnelBadges.append(
      makeDiaryBadge(`开口率 ${formatUsageRatioPct(funnel.reply_rate)}`, "persona-badge persona-badge-accent"),
      makeDiaryBadge(
        `品控拦截率 ${formatUsageRatioPct(funnel.critic_drop_rate)}`,
        critDrop > 0 ? "persona-badge persona-badge-warning" : "persona-badge"
      ),
      makeDiaryBadge(`表情配图率 ${formatUsageRatioPct(funnel.sticker_rate)}`, "persona-badge badge-success")
    );
  }

  const maxBase = Math.max(dirEval, dirReply, spkGen, delivered, critTrig, 1);
  if (dirEval === 0 && spkGen === 0 && delivered === 0 && critTrig === 0) {
    const empty = document.createElement("div");
    empty.className = "usage-empty";
    empty.textContent = "当前时间窗内暂无 Trace 决策与品控记录。";
    els.usageFunnelBody.appendChild(empty);
    return;
  }

  const steps = [
    {
      label: "Director 评估",
      count: dirEval,
      sub: `${formatFullNumber(dirEval)} 批`,
      cls: "",
    },
    {
      label: "决定开口 (reply)",
      count: dirReply,
      sub: `${formatFullNumber(dirReply)} 次 (${formatUsageRatioPct(funnel.reply_rate)})`,
      cls: "",
    },
    {
      label: "Speaker 产出草稿",
      count: spkGen,
      sub:
        spkNoReply > 0
          ? `${formatFullNumber(spkGen)} 次 · 主动弃答 ${formatFullNumber(spkNoReply)}`
          : `${formatFullNumber(spkGen)} 次`,
      cls: "is-speaker",
    },
    {
      label: "品控闸放行 / 拦截",
      count: critTrig,
      sub: `${formatFullNumber(critPass)} 放行 / ${formatFullNumber(critDrop)} 拦截`,
      cls: critDrop > 0 ? "is-drop" : "is-pass",
    },
    {
      label: "最终送达",
      count: delivered,
      sub: `${formatFullNumber(delivered)} 条`,
      cls: "is-pass",
    },
    {
      label: "表情包配图",
      count: stickerDeliv,
      sub: `${formatFullNumber(stickerDeliv)} 条 (${formatUsageRatioPct(funnel.sticker_rate)})`,
      cls: "is-sticker",
    },
  ];

  const frag = document.createDocumentFragment();
  for (const st of steps) {
    const row = document.createElement("div");
    row.className = "usage-funnel-row";

    const lbl = document.createElement("div");
    lbl.className = "usage-funnel-label";
    lbl.textContent = st.label;

    const track = document.createElement("div");
    track.className = "usage-funnel-track";
    const bar = document.createElement("div");
    bar.className = `usage-funnel-bar${st.cls ? ` ${st.cls}` : ""}`;
    const pct = st.count > 0 ? Math.max(2, Math.min(100, (st.count / maxBase) * 100)) : 0;
    bar.style.width = `${pct.toFixed(1)}%`;
    track.appendChild(bar);

    const val = document.createElement("div");
    val.className = "usage-funnel-val mono";
    val.textContent = st.sub;

    row.append(lbl, track, val);
    frag.appendChild(row);
  }
  els.usageFunnelBody.appendChild(frag);
}

function renderUsageSessionTable(data, shareByTokens, shareDenom) {
  if (!els.usageSessionTable) return;
  const rows = Array.isArray(data?.by_session) ? data.by_session : [];
  if (els.usageSessionCount) {
    els.usageSessionCount.textContent = `${rows.length} 项`;
  }
  els.usageSessionTable.textContent = "";
  if (rows.length === 0) {
    const empty = document.createElement("div");
    empty.className = "usage-empty";
    empty.textContent = "当前条件下暂无按群 / 会话消耗记录。";
    els.usageSessionTable.appendChild(empty);
    return;
  }

  const table = document.createElement("table");
  table.className = "usage-table";
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const [label, num] of [
    ["群 / 会话", false],
    ["绑定角色", false],
    ["调用构成", false],
    ["输入 / 未命中", true],
    ["缓存命中率", true],
    ["单次开口成本", true],
    [shareByTokens ? "Token 占比" : "请求占比", false],
  ]) {
    const th = document.createElement("th");
    th.textContent = label;
    if (num) th.className = "usage-num-col";
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  const curSession = state.usageSession || "all";
  for (const row of rows) {
    const sk = String(row.session_key || "");
    const filterVal = getUsageSessionFilterValue(sk);
    const tr = document.createElement("tr");
    tr.className = "usage-session-row";
    tr.setAttribute("data-usage-session-row", filterVal);
    if (curSession === filterVal) tr.classList.add("is-selected");

    const tdName = document.createElement("td");
    const nameWrap = document.createElement("div");
    nameWrap.className = "usage-session-name-wrap";
    const typeText =
      row.session_type === "group"
        ? "群聊"
        : row.session_type === "private"
          ? "私聊"
          : "全局";
    const typeCls =
      row.session_type === "group"
        ? "persona-badge persona-badge-accent"
        : row.session_type === "private"
          ? "persona-badge badge-success"
          : "persona-badge";
    const titleEl = document.createElement("span");
    titleEl.className = "usage-session-title";
    titleEl.textContent = String(row.session_name || (sk || "全局 / 系统任务"));
    titleEl.title = sk || "全局 / 系统任务";
    nameWrap.append(makeDiaryBadge(typeText, typeCls), titleEl);
    tdName.appendChild(nameWrap);

    const tdPersona = document.createElement("td");
    if (row.bound_persona_name) {
      tdPersona.appendChild(makeDiaryBadge(String(row.bound_persona_name), "persona-badge"));
    } else {
      tdPersona.textContent = "--";
    }

    const sc = row.scene_counts || {};
    const tdBreakdown = document.createElement("td");
    tdBreakdown.className = "usage-session-breakdown mono";
    tdBreakdown.textContent = `场控 ${formatFullNumber(sc.director || 0)} · 发言 ${formatFullNumber(
      sc.speaker || 0
    )} · 识图 ${formatFullNumber(sc.vision || 0)} · 品控 ${formatFullNumber(sc.critic || 0)}`;

    const tdIn = document.createElement("td");
    tdIn.className = "usage-num-col mono";
    const uncached = Number(
      row.uncached_input_tokens ?? Math.max(0, Number(row.input_tokens || 0) - Number(row.cached_tokens || 0))
    );
    tdIn.textContent = `${formatCompactNumber(row.input_tokens || 0)} / ${formatCompactNumber(uncached)}`;
    tdIn.title = `总输入 ${formatFullNumber(row.input_tokens || 0)} · 未命中 ${formatFullNumber(
      uncached
    )} · 等效输入 ${formatFullNumber(row.effective_input_tokens ?? uncached)}`;

    const tdCache = document.createElement("td");
    tdCache.className = "usage-num-col mono";
    tdCache.textContent = formatCacheHitRate(row.cache_hit_rate);
    applyCacheHitTierClass(tdCache, row.cache_hit_rate);

    const tdCost = document.createElement("td");
    tdCost.className = "usage-num-col mono";
    tdCost.textContent =
      row.tokens_per_reply !== null && row.tokens_per_reply !== undefined
        ? `${formatCompactNumber(row.tokens_per_reply)} / 回复`
        : "--";

    const tdShare = buildUsageShareCell(
      shareByTokens ? Number(row.total_tokens || 0) : Number(row.request_count || 0),
      shareDenom
    );

    tr.append(tdName, tdPersona, tdBreakdown, tdIn, tdCache, tdCost, tdShare);
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  els.usageSessionTable.appendChild(table);
}

function renderUsageHeatmap(data) {
  if (!els.usageHeatmapGrid) return;
  els.usageHeatmapGrid.textContent = "";
  const items = Array.isArray(data?.hourly_heatmap) ? data.hourly_heatmap : [];
  if (items.length === 0) {
    if (els.usageHeatmapPeak) els.usageHeatmapPeak.textContent = "峰值：--";
    const empty = document.createElement("div");
    empty.className = "usage-empty";
    empty.textContent = "暂无 24 小时作息热力数据。";
    els.usageHeatmapGrid.appendChild(empty);
    return;
  }

  let maxVal = 0;
  let peakHour = -1;
  let useTokens = false;
  for (const it of items) {
    if (Number(it.total_tokens || 0) > 0) {
      useTokens = true;
      break;
    }
  }
  for (const it of items) {
    const val = useTokens ? Number(it.total_tokens || 0) : Number(it.request_count || 0);
    if (val > maxVal) {
      maxVal = val;
      peakHour = Number(it.hour || 0);
    }
  }

  if (els.usageHeatmapPeak) {
    els.usageHeatmapPeak.textContent =
      maxVal > 0 && peakHour >= 0
        ? `峰值：${String(peakHour).padStart(2, "0")}:00（${formatCompactNumber(maxVal)} ${
            useTokens ? "Tokens" : "次"
          }）`
        : "峰值：暂无数据";
  }

  const frag = document.createDocumentFragment();
  for (const it of items) {
    const hour = Number(it.hour || 0);
    const val = useTokens ? Number(it.total_tokens || 0) : Number(it.request_count || 0);
    let level = 0;
    if (val > 0 && maxVal > 0) {
      const ratio = val / maxVal;
      if (ratio >= 0.75) level = 4;
      else if (ratio >= 0.45) level = 3;
      else if (ratio >= 0.2) level = 2;
      else level = 1;
    }
    const cell = document.createElement("div");
    cell.className = `usage-heatmap-cell is-heat-${level}`;
    if (maxVal > 0 && hour === peakHour) cell.classList.add("is-peak");
    cell.setAttribute("data-usage-heat-hour", String(hour));
    cell.title = `${String(hour).padStart(2, "0")}:00 - ${String(hour).padStart(
      2,
      "0"
    )}:59\n总 Token：${formatFullNumber(it.total_tokens || 0)}（输入 ${formatFullNumber(
      it.input_tokens || 0
    )} / 缓存 ${formatFullNumber(it.cached_tokens || 0)} / 输出 ${formatFullNumber(
      it.output_tokens || 0
    )}）\n请求数：${formatFullNumber(it.request_count || 0)}\n缓存命中率：${formatCacheHitRate(
      it.cache_hit_rate
    )}`;

    const valEl = document.createElement("span");
    valEl.className = "usage-heatmap-val mono";
    valEl.textContent = val > 0 ? formatCompactNumber(val) : "·";

    const hrEl = document.createElement("span");
    hrEl.className = "usage-heatmap-hour mono";
    hrEl.textContent = String(hour).padStart(2, "0");

    cell.append(valEl, hrEl);
    frag.appendChild(cell);
  }
  els.usageHeatmapGrid.appendChild(frag);
}

function renderUsageLatencyPanel(data) {
  if (!els.usageLatencyBody) return;
  els.usageLatencyBody.textContent = "";
  if (els.usageLatencySummary) els.usageLatencySummary.textContent = "";

  const lh = data?.latency_health || null;
  const sampleCount = Number(lh?.sample_count || 0);
  if (els.usageLatencyMeta) {
    els.usageLatencyMeta.textContent = lh?.window_clipped
      ? `样本 ${formatFullNumber(sampleCount)} 条（已截断，仅含近期明细）`
      : `样本 ${formatFullNumber(sampleCount)} 条`;
  }

  if (!lh || sampleCount === 0) {
    const empty = document.createElement("div");
    empty.className = "usage-empty";
    empty.textContent = "当前条件下暂无 model_calls 延迟明细记录。";
    els.usageLatencyBody.appendChild(empty);
    return;
  }

  const ov = lh.overall || {};
  if (els.usageLatencySummary) {
    els.usageLatencySummary.append(
      makeDiaryBadge(`整体 P50 ${formatLatencyMs(ov.p50_ms)}`, "persona-badge persona-badge-accent"),
      makeDiaryBadge(`整体 P95 ${formatLatencyMs(ov.p95_ms)}`, "persona-badge"),
      makeDiaryBadge(`平均 ${formatLatencyMs(ov.avg_ms)}`, "persona-badge"),
      makeDiaryBadge(
        `错误率 ${formatUsageRatioPct(ov.error_rate)} (${formatFullNumber(ov.error_count || 0)}/${formatFullNumber(
          ov.count || 0
        )})`,
        Number(ov.error_count || 0) > 0
          ? "persona-badge persona-badge-warning"
          : "persona-badge badge-success"
      )
    );
    if (lh.window_clipped) {
      els.usageLatencySummary.appendChild(
        makeDiaryBadge("受 5,000 条明细保留期限制，更早窗口已截断", "persona-badge persona-badge-warning")
      );
    }
  }

  const buildSubTable = (title, items, nameFn) => {
    const card = document.createElement("div");
    card.className = "usage-latency-subcard";
    const h4 = document.createElement("h4");
    h4.className = "usage-latency-subtitle";
    h4.textContent = title;
    card.appendChild(h4);

    if (!items || items.length === 0) {
      const empty = document.createElement("div");
      empty.className = "usage-empty";
      empty.textContent = "暂无明细";
      card.appendChild(empty);
      return card;
    }

    const wrap = document.createElement("div");
    wrap.className = "usage-table-wrap";
    const table = document.createElement("table");
    table.className = "usage-table";
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    for (const [lbl, num] of [
      ["分组", false],
      ["样本", true],
      ["P50", true],
      ["P95", true],
      ["平均", true],
      ["错误率", true],
    ]) {
      const th = document.createElement("th");
      th.textContent = lbl;
      if (num) th.className = "usage-num-col";
      hr.appendChild(th);
    }
    thead.appendChild(hr);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    for (const row of items) {
      const tr = document.createElement("tr");
      const tdName = document.createElement("td");
      tdName.textContent = nameFn(row);
      const tdCnt = document.createElement("td");
      tdCnt.className = "usage-num-col mono";
      tdCnt.textContent = formatFullNumber(row.count || 0);
      const tdP50 = document.createElement("td");
      tdP50.className = "usage-num-col mono";
      tdP50.textContent = formatLatencyMs(row.p50_ms);
      const tdP95 = document.createElement("td");
      tdP95.className = "usage-num-col mono";
      tdP95.textContent = formatLatencyMs(row.p95_ms);
      const tdAvg = document.createElement("td");
      tdAvg.className = "usage-num-col mono";
      tdAvg.textContent = formatLatencyMs(row.avg_ms);
      const tdErr = document.createElement("td");
      tdErr.className = "usage-num-col mono";
      tdErr.textContent = formatUsageRatioPct(row.error_rate);
      if (Number(row.error_count || 0) > 0) {
        tdErr.classList.add("usage-cache-tier-low");
      }
      tr.append(tdName, tdCnt, tdP50, tdP95, tdAvg, tdErr);
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    wrap.appendChild(table);
    card.appendChild(wrap);
    return card;
  };

  els.usageLatencyBody.append(
    buildSubTable("按 Agent 延迟健康度", lh.by_agent, (r) => formatUsageAgentLabel(r.agent)),
    buildSubTable("按模型延迟健康度", lh.by_model, (r) => String(r.model || "unknown"))
  );
}

function renderUsageAgentDistribution(data) {
  if (!els.usageAgentDistBar || !els.usageAgentDistLegend) return;
  els.usageAgentDistBar.textContent = "";
  els.usageAgentDistLegend.textContent = "";

  const dist = Array.isArray(data?.agent_distribution) ? data.agent_distribution : [];
  const totalTok = dist.reduce((s, r) => s + Number(r?.total_tokens || 0), 0);
  const totalReq = dist.reduce((s, r) => s + Number(r?.request_count || 0), 0);
  const useTokens = totalTok > 0;
  const denom = useTokens ? totalTok : totalReq;

  if (els.usageAgentDistHint) {
    els.usageAgentDistHint.textContent =
      state.usageAgent && state.usageAgent !== "all"
        ? `当前筛选：${formatUsageAgentLabel(state.usageAgent)}（再点恢复全部）`
        : "点击色段或标签联动筛选";
  }

  if (dist.length === 0 || denom <= 0) {
    const empty = document.createElement("div");
    empty.className = "usage-empty";
    empty.textContent = "当前条件下暂无 Agent 用量分布数据。";
    els.usageAgentDistLegend.appendChild(empty);
    return;
  }

  for (const item of dist) {
    const ag = String(item.agent || "");
    const meta = USAGE_AGENT_META[ag] || { label: ag || "未知", shortLabel: ag, color: "var(--accent)" };
    const val = useTokens ? Number(item.total_tokens || 0) : Number(item.request_count || 0);
    if (val <= 0) continue;
    const pct = (val / denom) * 100;
    const isSelected = state.usageAgent === ag;
    const isDimmed = state.usageAgent !== "all" && !isSelected;

    const seg = document.createElement("button");
    seg.type = "button";
    seg.className = "usage-dist-seg";
    if (isSelected) seg.classList.add("is-selected");
    if (isDimmed) seg.classList.add("is-dimmed");
    seg.setAttribute("data-usage-agent-toggle", ag);
    seg.style.width = `${Math.max(1.2, pct)}%`;
    seg.style.background = meta.color;
    seg.title = `${meta.label}：${pct.toFixed(1)}%（${formatCompactNumber(val)} ${
      useTokens ? "Tokens" : "次请求"
    }）`;
    els.usageAgentDistBar.appendChild(seg);

    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "usage-dist-chip";
    if (isSelected) chip.classList.add("is-selected");
    if (isDimmed) chip.classList.add("is-dimmed");
    chip.setAttribute("data-usage-agent-toggle", ag);

    const dot = document.createElement("span");
    dot.className = "usage-agent-dot";
    dot.style.background = meta.color;
    const txt = document.createElement("span");
    txt.textContent = `${meta.shortLabel} ${pct.toFixed(1)}%`;
    chip.append(dot, txt);
    chip.title = seg.title;
    els.usageAgentDistLegend.appendChild(chip);
  }
}

function renderUsageTrendChart(data) {
  if (!els.usageTrendChart) return;
  els.usageTrendChart.textContent = "";
  if (els.usageChartLegend) els.usageChartLegend.textContent = "";

  const mode = state.usageChartMode || "tokens";
  const series = Array.isArray(data?.series) ? data.series : [];

  if (els.usageChartMetricPill) {
    els.usageChartMetricPill.textContent =
      mode === "cache" ? "Prompt 缓存命中率" : mode === "requests" ? "请求数" : "Token 构成";
  }

  if (els.usageChartLegend && mode === "tokens") {
    for (const [cls, label] of [
      ["is-cached", "缓存命中输入"],
      ["is-uncached", "未命中新输入"],
      ["is-output", "输出 Token"],
    ]) {
      const item = document.createElement("span");
      item.className = "usage-legend-item";
      const sw = document.createElement("span");
      sw.className = `usage-legend-swatch ${cls}`;
      const lb = document.createElement("span");
      lb.textContent = label;
      item.append(sw, lb);
      els.usageChartLegend.appendChild(item);
    }
  } else if (els.usageChartLegend && mode === "cache") {
    for (const [cls, label] of [
      ["is-cached", "≥70% 优秀"],
      ["is-uncached", "40–69% 一般"],
      ["is-output", "<40% 偏低"],
    ]) {
      const item = document.createElement("span");
      item.className = "usage-legend-item";
      const sw = document.createElement("span");
      sw.className = `usage-legend-swatch ${cls}`;
      const lb = document.createElement("span");
      lb.textContent = label;
      item.append(sw, lb);
      els.usageChartLegend.appendChild(item);
    }
  }

  const maxTokens = series.reduce((m, pt) => Math.max(m, Number(pt?.total_tokens || 0)), 0);
  const maxReqs = series.reduce((m, pt) => Math.max(m, Number(pt?.request_count || 0)), 0);
  const hasAnyCache = series.some(
    (pt) => pt?.cache_hit_rate !== null && pt?.cache_hit_rate !== undefined
  );
  const hasData =
    mode === "tokens"
      ? maxTokens > 0
      : mode === "cache"
        ? hasAnyCache
        : maxReqs > 0;

  if (series.length === 0 || !hasData) {
    const empty = document.createElement("div");
    empty.className = "usage-empty";
    empty.textContent = "当前时间窗与筛选条件下暂无用量趋势数据。";
    els.usageTrendChart.appendChild(empty);
    return;
  }

  const barsWrap = document.createElement("div");
  barsWrap.className = "usage-chart-bars";
  const step = series.length > 20 ? 3 : series.length > 12 ? 2 : 1;

  for (let i = 0; i < series.length; i += 1) {
    const pt = series[i] || {};
    const ptTokens = Number(pt.total_tokens || 0);
    const ptReqs = Number(pt.request_count || 0);
    const ptErrs = Number(pt.error_count || 0);
    const ptHits = Number(pt.local_cache_hits || 0);
    const ptIn = Number(pt.input_tokens || 0);
    const ptCached = Number(pt.cached_tokens || 0);
    const ptUncached = Number(
      pt.uncached_input_tokens ?? Math.max(0, ptIn - ptCached)
    );
    const ptOut = Number(pt.output_tokens || 0);
    const ptRate =
      pt.cache_hit_rate !== undefined
        ? pt.cache_hit_rate
        : ptIn > 0
          ? ptCached / ptIn
          : null;

    const col = document.createElement("div");
    col.className = "usage-bar-col";
    const tipLines = [
      `时段：${pt.label || "--"}`,
      `请求：${formatFullNumber(ptReqs)}（失败 ${formatFullNumber(ptErrs)}${
        ptHits > 0 ? `，省调 ${formatFullNumber(ptHits)}` : ""
      }）`,
      `缓存命中：${formatFullNumber(ptCached)} · 新输入：${formatFullNumber(ptUncached)}`,
      `命中率：${formatCacheHitRate(ptRate)}`,
      `输出：${formatFullNumber(ptOut)} · 总计：${formatFullNumber(ptTokens)} Tokens`,
    ];
    col.title = tipLines.join("\n");

    const track = document.createElement("div");
    track.className = "usage-bar-track";

    if (mode === "tokens") {
      if (ptTokens <= 0) {
        const zero = document.createElement("div");
        zero.className = "usage-bar-fill is-zero";
        zero.style.height = "2px";
        track.appendChild(zero);
      } else {
        const pct = Math.max(4, Math.round((ptTokens / maxTokens) * 100));
        const stack = document.createElement("div");
        stack.className = "usage-bar-stack";
        stack.style.height = `${pct}%`;

        const segSpecs = [
          ["is-cached", ptCached],
          ["is-uncached", ptUncached],
          ["is-output", ptOut],
        ];
        for (const [cls, segVal] of segSpecs) {
          if (segVal <= 0) continue;
          const seg = document.createElement("div");
          seg.className = `usage-bar-seg ${cls}`;
          seg.style.height = `${(segVal / ptTokens) * 100}%`;
          stack.appendChild(seg);
        }
        track.appendChild(stack);
      }
    } else if (mode === "cache") {
      const fill = document.createElement("div");
      if (ptRate === null || ptRate === undefined) {
        fill.className = "usage-bar-fill is-zero";
        fill.style.height = "2px";
      } else {
        const tier = classifyCacheHitTier(ptRate);
        fill.className = `usage-bar-fill is-tier-${tier}`;
        fill.style.height = `${Math.max(4, Math.round(Number(ptRate) * 100))}%`;
      }
      track.appendChild(fill);
    } else {
      const fill = document.createElement("div");
      const pct = maxReqs > 0 ? Math.round((ptReqs / maxReqs) * 100) : 0;
      fill.className = ptReqs > 0 ? "usage-bar-fill" : "usage-bar-fill is-zero";
      fill.style.height = ptReqs > 0 ? `${Math.max(4, pct)}%` : "2px";
      track.appendChild(fill);
    }

    const lbl = document.createElement("span");
    lbl.className = "usage-bar-label mono";
    const showLabel = i === 0 || i === series.length - 1 || i % step === 0;
    lbl.textContent = showLabel ? String(pt.label || "") : "";

    col.append(track, lbl);
    barsWrap.appendChild(col);
  }
  els.usageTrendChart.appendChild(barsWrap);
}

function renderUsagePersonaTable(data) {
  const byPersona = Array.isArray(data?.by_persona) ? data.by_persona : [];
  if (els.usagePersonaCount) {
    els.usagePersonaCount.textContent = `${byPersona.length} 项`;
  }
  if (!els.usagePersonaTable) return;
  els.usagePersonaTable.textContent = "";
  if (byPersona.length === 0) {
    const empty = document.createElement("div");
    empty.className = "usage-empty";
    empty.textContent = "暂无按角色汇总记录。";
    els.usagePersonaTable.appendChild(empty);
    return;
  }

  const totalTok = byPersona.reduce((s, r) => s + Number(r?.total_tokens || 0), 0);
  const totalReq = byPersona.reduce((s, r) => s + Number(r?.request_count || 0), 0);
  const shareByTokens = totalTok > 0;
  const shareDenom = shareByTokens ? totalTok : totalReq;

  const table = document.createElement("table");
  table.className = "usage-table";
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const [label, num] of [
    ["角色", false],
    ["请求 / 失败", true],
    ["输入 Token", true],
    ["缓存命中率", true],
    ["输出 Token", true],
    ["单次均值 (入/出)", true],
    [shareByTokens ? "Token 占比" : "请求占比", false],
  ]) {
    const th = document.createElement("th");
    th.textContent = label;
    if (num) th.className = "usage-num-col";
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const row of byPersona) {
    const pid = String(row.persona_id || "");
    const filterVal = getUsagePersonaFilterValue(pid);
    const tr = document.createElement("tr");
    tr.className = "usage-persona-row";
    if (state.usagePersona === filterVal) tr.classList.add("is-active");
    tr.setAttribute("data-usage-persona-row", filterVal);
    tr.title = "点击联动筛选该角色（再点一次恢复全部）";

    const tdName = document.createElement("td");
    const nameMain = document.createElement("span");
    nameMain.textContent = String(
      row.persona_name || (pid || "全局后台 / 历史未归属")
    );
    tdName.appendChild(nameMain);
    if (pid && row.persona_name && row.persona_name !== pid) {
      const subId = document.createElement("span");
      subId.className = "usage-sub-note mono";
      subId.textContent = pid;
      tdName.appendChild(subId);
    }

    const tdReq = document.createElement("td");
    tdReq.className = "usage-num-col mono";
    tdReq.textContent = `${formatFullNumber(row.request_count || 0)} / ${formatFullNumber(
      row.error_count || 0
    )}`;

    const tdIn = document.createElement("td");
    tdIn.className = "usage-num-col mono";
    tdIn.textContent = formatCompactNumber(row.input_tokens || 0);
    tdIn.title = `${formatFullNumber(row.input_tokens || 0)} Input Tokens`;

    const tdCache = document.createElement("td");
    tdCache.className = "usage-num-col mono";
    tdCache.textContent = formatCacheHitRate(row.cache_hit_rate);
    applyCacheHitTierClass(tdCache, row.cache_hit_rate);
    const cacheTitleParts = [];
    if (Number(row.cached_tokens || 0) > 0) {
      cacheTitleParts.push(`缓存命中 ${formatFullNumber(row.cached_tokens)} Tokens`);
    }
    if (Number(row.cache_creation_tokens || 0) > 0) {
      cacheTitleParts.push(`缓存写入 ${formatFullNumber(row.cache_creation_tokens)} Tokens`);
      const note = document.createElement("span");
      note.className = "usage-sub-note";
      note.textContent = `写缓 ${formatCompactNumber(row.cache_creation_tokens)}`;
      tdCache.appendChild(note);
    }
    if (cacheTitleParts.length > 0) {
      tdCache.title = cacheTitleParts.join(" · ");
    }

    const tdOut = document.createElement("td");
    tdOut.className = "usage-num-col mono";
    tdOut.textContent = formatCompactNumber(row.output_tokens || 0);
    if (Number(row.reasoning_tokens || 0) > 0) {
      const note = document.createElement("span");
      note.className = "usage-sub-note";
      note.textContent = `思考 ${formatCompactNumber(row.reasoning_tokens)}`;
      tdOut.appendChild(note);
    }

    const tdAvg = document.createElement("td");
    tdAvg.className = "usage-num-col mono";
    tdAvg.textContent = `${formatCompactNumber(row.avg_input_tokens || 0)} / ${formatCompactNumber(
      row.avg_output_tokens || 0
    )}`;

    const tdShare = buildUsageShareCell(
      shareByTokens ? Number(row.total_tokens || 0) : Number(row.request_count || 0),
      shareDenom
    );

    tr.append(tdName, tdReq, tdIn, tdCache, tdOut, tdAvg, tdShare);
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  els.usagePersonaTable.appendChild(table);
}

function renderUsageAgentTable(data, shareByTokens, shareDenom) {
  const byAgent = Array.isArray(data?.by_agent) ? data.by_agent : [];
  if (els.usageAgentCount) {
    els.usageAgentCount.textContent = `${byAgent.length} 项`;
  }
  if (!els.usageAgentTable) return;
  els.usageAgentTable.textContent = "";
  if (byAgent.length === 0) {
    const empty = document.createElement("div");
    empty.className = "usage-empty";
    empty.textContent = "暂无按 Agent 拆分记录。";
    els.usageAgentTable.appendChild(empty);
    return;
  }

  const table = document.createElement("table");
  table.className = "usage-table";
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const [label, num] of [
    ["Agent / 子场景", false],
    ["请求 / 失败 / 省调", true],
    ["输入 Token", true],
    ["缓存命中率", true],
    ["输出 Token", true],
    ["平均耗时", true],
    [shareByTokens ? "Token 占比" : "请求占比", false],
  ]) {
    const th = document.createElement("th");
    th.textContent = label;
    if (num) th.className = "usage-num-col";
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const row of byAgent) {
    const ag = String(row.agent || "");
    const meta = USAGE_AGENT_META[ag] || { label: ag || "未知 Agent", color: "var(--accent)" };
    const scenes = Array.isArray(row.scenes) ? row.scenes : [];
    const expanded = state.usageExpandedAgents.has(ag);

    const tr = document.createElement("tr");
    tr.className = "usage-agent-row";
    if (state.usageAgent === ag) tr.classList.add("is-active");
    tr.setAttribute("data-usage-agent-expand", ag);

    const tdName = document.createElement("td");
    const nameWrap = document.createElement("div");
    nameWrap.className = "usage-agent-name-cell";

    const expBtn = document.createElement("button");
    expBtn.type = "button";
    expBtn.className = "usage-expand-btn";
    expBtn.setAttribute("data-usage-agent-expand", ag);
    expBtn.setAttribute("aria-expanded", String(expanded));
    expBtn.textContent = expanded ? "▾" : "▸";
    expBtn.title = expanded ? "收起子场景" : "展开子场景";

    const dot = document.createElement("span");
    dot.className = "usage-agent-dot";
    dot.style.background = meta.color;

    const lblSpan = document.createElement("span");
    lblSpan.textContent = meta.label;

    const filterBtn = document.createElement("button");
    filterBtn.type = "button";
    filterBtn.className = "usage-agent-filter-btn";
    if (state.usageAgent === ag) filterBtn.classList.add("is-active");
    filterBtn.setAttribute("data-usage-agent-filter", ag);
    filterBtn.textContent = state.usageAgent === ag ? "已选" : "仅看";

    nameWrap.append(expBtn, dot, lblSpan, filterBtn);
    tdName.appendChild(nameWrap);
    if (scenes.length > 0) {
      const sub = document.createElement("span");
      sub.className = "usage-sub-note";
      sub.textContent = `${scenes.length} 个子场景 · 均值入 ${formatCompactNumber(
        row.avg_input_tokens || 0
      )} / 出 ${formatCompactNumber(row.avg_output_tokens || 0)}`;
      tdName.appendChild(sub);
    }

    const tdReq = document.createElement("td");
    tdReq.className = "usage-num-col mono";
    tdReq.textContent = `${formatFullNumber(row.request_count || 0)} / ${formatFullNumber(
      row.error_count || 0
    )} / ${formatFullNumber(row.local_cache_hits || 0)}`;

    const tdIn = document.createElement("td");
    tdIn.className = "usage-num-col mono";
    tdIn.textContent = formatCompactNumber(row.input_tokens || 0);
    tdIn.title = `${formatFullNumber(row.input_tokens || 0)} Input Tokens`;

    const tdCache = document.createElement("td");
    tdCache.className = "usage-num-col mono";
    tdCache.textContent = formatCacheHitRate(row.cache_hit_rate);
    applyCacheHitTierClass(tdCache, row.cache_hit_rate);
    const cacheTitleParts = [];
    if (Number(row.cached_tokens || 0) > 0) {
      cacheTitleParts.push(`缓存命中 ${formatFullNumber(row.cached_tokens)} Tokens`);
    }
    if (Number(row.cache_creation_tokens || 0) > 0) {
      cacheTitleParts.push(`缓存写入 ${formatFullNumber(row.cache_creation_tokens)} Tokens`);
      const note = document.createElement("span");
      note.className = "usage-sub-note";
      note.textContent = `写缓 ${formatCompactNumber(row.cache_creation_tokens)}`;
      tdCache.appendChild(note);
    }
    if (cacheTitleParts.length > 0) {
      tdCache.title = cacheTitleParts.join(" · ");
    }

    const tdOut = document.createElement("td");
    tdOut.className = "usage-num-col mono";
    tdOut.textContent = formatCompactNumber(row.output_tokens || 0);
    if (Number(row.reasoning_tokens || 0) > 0) {
      const note = document.createElement("span");
      note.className = "usage-sub-note";
      note.textContent = `思考 ${formatCompactNumber(row.reasoning_tokens)}`;
      tdOut.appendChild(note);
    }

    const tdLat = document.createElement("td");
    tdLat.className = "usage-num-col mono";
    tdLat.textContent = formatLatencyMs(row.avg_latency_ms);

    const tdShare = buildUsageShareCell(
      shareByTokens ? Number(row.total_tokens || 0) : Number(row.request_count || 0),
      shareDenom,
      meta.color
    );

    tr.append(tdName, tdReq, tdIn, tdCache, tdOut, tdLat, tdShare);
    tbody.appendChild(tr);

    if (expanded) {
      for (const sc of scenes) {
        const subTr = document.createElement("tr");
        subTr.className = "usage-scene-subrow";

        const sTdName = document.createElement("td");
        const rawScene = String(sc.scene || "");
        const sceneLbl = document.createElement("span");
        sceneLbl.textContent = formatUsageSceneLabel(rawScene);
        sceneLbl.title = rawScene;
        sTdName.appendChild(sceneLbl);
        sTdName.append(" ");
        sTdName.appendChild(makeUsageKindBadge(sc.kind));

        const models = Array.isArray(sc.models) ? sc.models : [];
        if (models.length > 0 || rawScene) {
          const metaLine = document.createElement("div");
          metaLine.className = "usage-scene-models";
          if (rawScene) {
            const codeChip = document.createElement("span");
            codeChip.className = "usage-model-chip mono";
            codeChip.textContent = rawScene;
            metaLine.appendChild(codeChip);
          }
          for (const m of models) {
            const mChip = document.createElement("span");
            mChip.className = "usage-model-chip mono";
            mChip.textContent = String(m);
            metaLine.appendChild(mChip);
          }
          sTdName.appendChild(metaLine);
        }

        const sTdReq = document.createElement("td");
        sTdReq.className = "usage-num-col mono";
        sTdReq.textContent = `${formatFullNumber(sc.request_count || 0)} / ${formatFullNumber(
          sc.error_count || 0
        )} / ${formatFullNumber(sc.local_cache_hits || 0)}`;

        const sTdIn = document.createElement("td");
        sTdIn.className = "usage-num-col mono";
        sTdIn.textContent = formatCompactNumber(sc.input_tokens || 0);

        const sTdCache = document.createElement("td");
        sTdCache.className = "usage-num-col mono";
        sTdCache.textContent = formatCacheHitRate(sc.cache_hit_rate);
        applyCacheHitTierClass(sTdCache, sc.cache_hit_rate);

        const sTdOut = document.createElement("td");
        sTdOut.className = "usage-num-col mono";
        sTdOut.textContent = formatCompactNumber(sc.output_tokens || 0);
        if (Number(sc.reasoning_tokens || 0) > 0) {
          const note = document.createElement("span");
          note.className = "usage-sub-note";
          note.textContent = `思考 ${formatCompactNumber(sc.reasoning_tokens)}`;
          sTdOut.appendChild(note);
        }

        const sTdLat = document.createElement("td");
        sTdLat.className = "usage-num-col mono";
        sTdLat.textContent = formatLatencyMs(sc.avg_latency_ms);

        const sTdShare = buildUsageShareCell(
          shareByTokens ? Number(sc.total_tokens || 0) : Number(sc.request_count || 0),
          shareDenom,
          meta.color
        );

        subTr.append(sTdName, sTdReq, sTdIn, sTdCache, sTdOut, sTdLat, sTdShare);
        tbody.appendChild(subTr);
      }
    }
  }
  table.appendChild(tbody);
  els.usageAgentTable.appendChild(table);
}

function renderUsage() {
  const data = state.usageData;
  if (!data) {
    syncUsageFilterTabsDom();
    return;
  }

  syncUsagePersonaSelectOptions(data);
  if (typeof syncUsageSessionSelectOptions === "function") {
    syncUsageSessionSelectOptions(data);
  }
  syncUsageFilterTabsDom();

  if (els.usageTimezonePill) {
    els.usageTimezonePill.textContent = `时区：${data.timezone || "Asia/Shanghai"}`;
  }

  renderUsageAgentDistribution(data);

  const totals = data.totals || {};
  const reqCount = Number(totals.request_count || 0);
  const successCount = Number(
    totals.success_count ?? Math.max(0, reqCount - Number(totals.error_count || 0))
  );
  const errCount = Number(totals.error_count || 0);
  const localHits = Number(totals.local_cache_hits || 0);
  const inputTokens = Number(totals.input_tokens || 0);
  const cachedTokens = Number(totals.cached_tokens || 0);
  const cacheCreationTokens = Number(totals.cache_creation_tokens || 0);
  const uncachedTokens = Number(
    totals.uncached_input_tokens ?? Math.max(0, inputTokens - cachedTokens)
  );
  const effectiveInputTokens = Number(
    totals.effective_input_tokens ?? Math.round(uncachedTokens + cachedTokens * 0.1)
  );
  const cacheSavingsRatio = totals.cache_savings_ratio;
  const savingsPctText =
    cacheSavingsRatio !== null &&
    cacheSavingsRatio !== undefined &&
    Number.isFinite(Number(cacheSavingsRatio))
      ? `${(Number(cacheSavingsRatio) * 100).toFixed(1)}%`
      : "--";
  const outputTokens = Number(totals.output_tokens || 0);
  const reasoningTokens = Number(totals.reasoning_tokens || 0);
  const totalTokens = Number(totals.total_tokens || 0);
  const avgLatency = Number(totals.avg_latency_ms || 0);

  if (els.usageKpiGrid) {
    els.usageKpiGrid.textContent = "";
    const successRateText =
      reqCount > 0 ? `成功率 ${((successCount / reqCount) * 100).toFixed(1)}%` : "暂无请求";
    const reqSubParts = [
      successRateText,
      errCount > 0 ? `失败 ${formatFullNumber(errCount)}` : "失败 0",
    ];
    if (localHits > 0) {
      reqSubParts.push(`本地缓存省调 ${formatFullNumber(localHits)} 次`);
    }

    const outSubParts = [];
    if (reasoningTokens > 0) {
      outSubParts.push(`思考 Token ${formatCompactNumber(reasoningTokens)}`);
    }
    outSubParts.push(`平均耗时 ${formatLatencyMs(avgLatency)}`);

    const cacheTier = classifyCacheHitTier(totals.cache_hit_rate);
    const cacheBadgeCls =
      cacheTier === "high"
        ? "persona-badge badge-success"
        : cacheTier === "mid"
          ? "persona-badge persona-badge-accent"
          : cacheTier === "low"
            ? "persona-badge persona-badge-warning"
            : "persona-badge";
    const scopeHint = `${getUsagePersonaScopeLabel(data)} · ${
      state.usageAgent === "all" ? "全部 Agent" : formatUsageAgentLabel(state.usageAgent)
    }`;

    const cards = [
      {
        title: "总请求数",
        badge: errCount > 0 ? `失败 ${formatCompactNumber(errCount)}` : "正常",
        badgeCls:
          errCount > 0
            ? "persona-badge persona-badge-warning"
            : "persona-badge badge-success",
        value: formatCompactNumber(reqCount),
        valueTitle: `${formatFullNumber(reqCount)} 次请求`,
        sub: reqSubParts.join(" · "),
      },
      {
        title: "总输入 Token",
        badge: `总计 ${formatCompactNumber(totalTokens)}`,
        badgeCls: "persona-badge persona-badge-accent",
        value: formatCompactNumber(inputTokens),
        valueTitle: `未命中新输入 ${formatFullNumber(uncachedTokens)} + 缓存命中 ${formatFullNumber(
          cachedTokens
        )} · 等效计费输入 ${formatFullNumber(effectiveInputTokens)}`,
        sub: `未命中新输入 ${formatCompactNumber(uncachedTokens)} · 等效计费输入 ${formatCompactNumber(
          effectiveInputTokens
        )}`,
      },
      {
        title: "Prompt 缓存命中率",
        badge:
          cacheTier === "high"
            ? "高命中"
            : cacheTier === "mid"
              ? "中等"
              : cacheTier === "low"
                ? "偏低"
                : "Cache Hit",
        badgeCls: cacheBadgeCls,
        value: formatCacheHitRate(totals.cache_hit_rate),
        valueCls:
          cacheTier === "high"
            ? "usage-cache-tier-high"
            : cacheTier === "mid"
              ? "usage-cache-tier-mid"
              : cacheTier === "low"
                ? "usage-cache-tier-low"
                : "",
        valueTitle: `已命中缓存 ${formatFullNumber(cachedTokens)} / 缓存写入 ${formatFullNumber(
          cacheCreationTokens
        )} / 输入 ${formatFullNumber(
          inputTokens
        )} Tokens · 预计省流 ${savingsPctText}`,
        sub: `${
          cacheCreationTokens > 0
            ? `缓存写入 ${formatCompactNumber(cacheCreationTokens)} · `
            : ""
        }预计省流 ${savingsPctText} · 范围：${scopeHint}`,
      },
      {
        title: "总输出 Token",
        badge: formatLatencyMs(avgLatency),
        badgeCls: "persona-badge",
        value: formatCompactNumber(outputTokens),
        valueTitle: `${formatFullNumber(outputTokens)} Output Tokens${
          reasoningTokens > 0 ? `（含思考 ${formatFullNumber(reasoningTokens)}）` : ""
        }`,
        sub: outSubParts.join(" · "),
      },
    ];

    const frag = document.createDocumentFragment();
    for (const c of cards) {
      const card = document.createElement("div");
      card.className = "usage-kpi-card";
      const head = document.createElement("div");
      head.className = "kpi-card-head";
      const titleEl = document.createElement("span");
      titleEl.className = "kpi-title";
      titleEl.textContent = c.title;
      head.append(titleEl, makeDiaryBadge(c.badge, c.badgeCls));

      const valEl = document.createElement("div");
      valEl.className = `kpi-value mono${c.valueCls ? ` ${c.valueCls}` : ""}`;
      valEl.textContent = c.value;
      if (c.valueTitle) valEl.title = c.valueTitle;

      const subEl = document.createElement("div");
      subEl.className = "kpi-sub";
      subEl.textContent = c.sub;

      card.append(head, valEl, subEl);
      frag.appendChild(card);
    }
    els.usageKpiGrid.appendChild(frag);
  }

  renderUsageTrendChart(data);

  const shareByTokens = totalTokens > 0;
  const shareDenom = shareByTokens ? totalTokens : reqCount;

  renderUsagePersonaTable(data);
  renderUsageAgentTable(data, shareByTokens, shareDenom);
  if (typeof renderUsageFunnel === "function") renderUsageFunnel(data);
  if (typeof renderUsageSessionTable === "function") {
    renderUsageSessionTable(data, shareByTokens, shareDenom);
  }
  if (typeof renderUsageHeatmap === "function") renderUsageHeatmap(data);
  if (typeof renderUsageLatencyPanel === "function") renderUsageLatencyPanel(data);

  const byModel = Array.isArray(data.by_model) ? data.by_model : [];
  if (els.usageModelCount) {
    els.usageModelCount.textContent = `${byModel.length} 项`;
  }
  if (els.usageModelTable) {
    els.usageModelTable.textContent = "";
    if (byModel.length === 0) {
      const empty = document.createElement("div");
      empty.className = "usage-empty";
      empty.textContent = "暂无按模型汇总记录。";
      els.usageModelTable.appendChild(empty);
    } else {
      const table = document.createElement("table");
      table.className = "usage-table";
      const thead = document.createElement("thead");
      const headRow = document.createElement("tr");
      for (const [label, num] of [
        ["类型", false],
        ["模型名", false],
        ["请求 / 失败", true],
        ["输入 Token", true],
        ["缓存命中率", true],
        ["输出 Token", true],
        ["平均耗时", true],
        [shareByTokens ? "Token 占比" : "请求占比", false],
      ]) {
        const th = document.createElement("th");
        th.textContent = label;
        if (num) th.className = "usage-num-col";
        headRow.appendChild(th);
      }
      thead.appendChild(headRow);
      table.appendChild(thead);

      const tbody = document.createElement("tbody");
      for (const row of byModel) {
        const tr = document.createElement("tr");

        const tdKind = document.createElement("td");
        tdKind.appendChild(makeUsageKindBadge(row.kind));

        const tdModel = document.createElement("td");
        const modelSpan = document.createElement("span");
        modelSpan.className = "usage-model-name mono";
        modelSpan.textContent = String(row.model || "unknown");
        modelSpan.title = String(row.model || "unknown");
        tdModel.appendChild(modelSpan);

        const tdReq = document.createElement("td");
        tdReq.className = "usage-num-col mono";
        tdReq.textContent = `${formatFullNumber(row.request_count || 0)} / ${formatFullNumber(
          row.error_count || 0
        )}`;

        const tdIn = document.createElement("td");
        tdIn.className = "usage-num-col mono";
        tdIn.textContent = formatCompactNumber(row.input_tokens || 0);
        tdIn.title = `${formatFullNumber(row.input_tokens || 0)} Input Tokens`;

        const tdCache = document.createElement("td");
        tdCache.className = "usage-num-col mono";
        tdCache.textContent = formatCacheHitRate(row.cache_hit_rate);
        applyCacheHitTierClass(tdCache, row.cache_hit_rate);
        const cacheTitleParts = [];
        if (Number(row.cached_tokens || 0) > 0) {
          cacheTitleParts.push(`缓存命中 ${formatFullNumber(row.cached_tokens)} Tokens`);
        }
        if (Number(row.cache_creation_tokens || 0) > 0) {
          cacheTitleParts.push(`缓存写入 ${formatFullNumber(row.cache_creation_tokens)} Tokens`);
          const note = document.createElement("span");
          note.className = "usage-sub-note";
          note.textContent = `写缓 ${formatCompactNumber(row.cache_creation_tokens)}`;
          tdCache.appendChild(note);
        }
        if (cacheTitleParts.length > 0) {
          tdCache.title = cacheTitleParts.join(" · ");
        }

        const tdOut = document.createElement("td");
        tdOut.className = "usage-num-col mono";
        tdOut.textContent = formatCompactNumber(row.output_tokens || 0);
        tdOut.title = `${formatFullNumber(row.output_tokens || 0)} Output Tokens`;
        if (Number(row.reasoning_tokens || 0) > 0) {
          const note = document.createElement("span");
          note.className = "usage-sub-note";
          note.textContent = `思考 ${formatCompactNumber(row.reasoning_tokens)}`;
          tdOut.appendChild(note);
        }

        const tdLat = document.createElement("td");
        tdLat.className = "usage-num-col mono";
        tdLat.textContent = formatLatencyMs(row.avg_latency_ms);

        const tdShare = buildUsageShareCell(
          shareByTokens ? Number(row.total_tokens || 0) : Number(row.request_count || 0),
          shareDenom
        );

        tr.append(tdKind, tdModel, tdReq, tdIn, tdCache, tdOut, tdLat, tdShare);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      els.usageModelTable.appendChild(table);
    }
  }
}

async function loadUsage(opts) {
  const prefetchedRes = opts?.prefetchedRes ?? null;
  const reqSeq = ++state.usageReqSeq;
  state.usageLoading = true;
  syncUsageFilterTabsDom();
  if (els.btnUsageRefresh) {
    els.btnUsageRefresh.disabled = true;
    els.btnUsageRefresh.textContent = "刷新中...";
  }
  const params = new URLSearchParams();
  params.set("window", state.usageWindow || "today");
  params.set("kind", state.usageKind || "all");
  params.set("agent", state.usageAgent || "all");
  params.set("persona", state.usagePersona || "all");
  params.set("session", state.usageSession || "all");
  try {
    let res;
    if (prefetchedRes && !prefetchedRes.__error) {
      res = prefetchedRes;
    } else if (prefetchedRes && prefetchedRes.__error) {
      throw prefetchedRes.__error;
    } else {
      res = await apiFetch(`/api/usage?${params.toString()}`);
    }
    if (reqSeq !== state.usageReqSeq) return;
    const data = res.data || {};
    if (res.status === 401) {
      openAuthModal("请输入访问令牌以查看用量统计。");
      return;
    }
    if (!res.ok) {
      showToast(data.detail || "加载用量统计失败。", "danger");
      return;
    }
    state.usageData = data;
    state.usageLoaded = true;
    renderUsage();
  } catch (err) {
    if (reqSeq !== state.usageReqSeq) return;
    showToast(
      `加载用量统计失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    if (reqSeq === state.usageReqSeq) {
      state.usageLoading = false;
      if (els.btnUsageRefresh) {
        els.btnUsageRefresh.disabled = false;
        els.btnUsageRefresh.textContent = "刷新";
      }
    }
  }
}

/* ---------- Long-Term Memory Viewer ---------- */

const MEMORY_KIND_META = {
  fact: { label: "事实", cls: "persona-badge persona-badge-accent" },
  preference: { label: "偏好", cls: "persona-badge badge-success" },
  event: { label: "事件", cls: "persona-badge persona-badge-warning" },
  promise: { label: "约定", cls: "persona-badge persona-badge-default" },
};

const MEMORY_VIS_META = {
  public: { label: "公开", cls: "pill" },
  group_only: { label: "仅本群", cls: "pill" },
  private: { label: "私密", cls: "persona-badge persona-badge-warning" },
};

function syncSelectOptions(
  selectEl,
  values,
  defaultLabel,
  prefix,
  labelFormatter = null
) {
  if (!selectEl) return;
  const formatVal = (val) => {
    if (typeof labelFormatter === "function") {
      const formatted = labelFormatter(val);
      if (formatted) return formatted;
    }
    return prefix ? `${prefix} ${val}` : val;
  };
  const current = selectEl.value;
  selectEl.textContent = "";
  const allOpt = document.createElement("option");
  allOpt.value = "";
  allOpt.textContent = defaultLabel;
  selectEl.appendChild(allOpt);
  const seen = new Set();
  for (const val of values) {
    seen.add(val);
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = formatVal(val);
    selectEl.appendChild(opt);
  }
  if (current) {
    if (!seen.has(current)) {
      const extraOpt = document.createElement("option");
      extraOpt.value = current;
      extraOpt.textContent = formatVal(current);
      selectEl.appendChild(extraOpt);
    }
    selectEl.value = current;
  }
}

function applyMemoriesSubTabDom() {
  const tab = state.memoriesSubTab;
  const tabs = [
    ["items", els.memoriesTabItems],
    ["groups", els.memoriesTabGroups],
    ["jargon", els.memoriesTabJargon],
    ["users", els.memoriesTabUsers],
  ];
  for (const [key, btn] of tabs) {
    const active = tab === key;
    if (btn) {
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
  }
  if (els.memoryGroupFilter) {
    els.memoryGroupFilter.classList.remove("hidden");
  }
  if (els.memoryUserFilter) {
    els.memoryUserFilter.classList.toggle(
      "hidden",
      tab === "groups" || tab === "jargon"
    );
  }
  if (els.memoryStatusFilter) {
    els.memoryStatusFilter.classList.toggle("hidden", tab !== "items");
  }
  if (els.memoryKindFilter) {
    els.memoryKindFilter.classList.toggle("hidden", tab !== "items");
  }
}

function switchMemoriesSubTab(tab) {
  if (tab === state.memoriesSubTab) return;
  state.memoriesSubTab = tab;
  applyMemoriesSubTabDom();
  renderMemories();
}

function scheduleMemoriesFilterRefresh() {
  if (state.memoriesFilterTimer !== null) {
    window.clearTimeout(state.memoriesFilterTimer);
  }
  state.memoriesFilterTimer = window.setTimeout(() => {
    state.memoriesFilterTimer = null;
    void loadMemories();
  }, 250);
}

const RELATIONSHIP_SLOT_TITLES = new Set(["跟我相处", "我跟他的相处默契"]);

function hasRelationshipSlot(text) {
  const raw = String(text || "");
  return raw.includes("【跟我相处】") || raw.includes("【我跟他的相处默契】");
}

function renderStructuredProfile(container, text) {
  if (!container) return;
  container.textContent = "";
  const raw = String(text || "").trim();
  if (!raw) return;

  const slotRe = /【([^【】]{1,24})】/g;
  const matches = [];
  let m;
  while ((m = slotRe.exec(raw)) !== null) {
    matches.push({
      title: String(m[1] || "").trim(),
      start: m.index,
      end: slotRe.lastIndex,
    });
  }

  if (matches.length === 0) {
    const plain = document.createElement("div");
    plain.className = "profile-plain-text";
    plain.textContent = raw;
    container.appendChild(plain);
    return;
  }

  const list = document.createElement("div");
  list.className = "profile-slots-list";

  const leading = raw.slice(0, matches[0].start).trim();
  if (leading) {
    const leadEl = document.createElement("div");
    leadEl.className = "profile-plain-text";
    leadEl.textContent = leading;
    list.appendChild(leadEl);
  }

  for (let i = 0; i < matches.length; i += 1) {
    const cur = matches[i];
    const nextStart = i + 1 < matches.length ? matches[i + 1].start : raw.length;
    const bodyText = raw
      .slice(cur.end, nextStart)
      .replace(/^[\s:：\-—]+/, "")
      .trim();

    const slotCard = document.createElement("div");
    slotCard.className = "profile-slot-card";
    if (RELATIONSHIP_SLOT_TITLES.has(cur.title)) {
      slotCard.classList.add("is-relationship");
    }

    const badge = document.createElement("span");
    badge.className = "profile-slot-badge";
    badge.textContent = `【${cur.title}】`;
    slotCard.appendChild(badge);

    if (bodyText) {
      const bodyEl = document.createElement("div");
      bodyEl.className = "profile-slot-body";
      bodyEl.textContent = bodyText;
      slotCard.appendChild(bodyEl);
    }

    list.appendChild(slotCard);
  }

  container.appendChild(list);
}

function makeProfileField(label, value, extraCls = "", { structured = false } = {}) {
  const box = document.createElement("div");
  box.className = extraCls
    ? `memory-profile-field ${extraCls}`
    : "memory-profile-field";
  const lbl = document.createElement("span");
  lbl.className = "memory-profile-label";
  lbl.textContent = label;
  const val = document.createElement("div");
  val.className = "memory-profile-val";
  const text = value && String(value).trim() ? String(value).trim() : "";
  if (text && structured) {
    renderStructuredProfile(val, text);
  } else {
    val.textContent = text || "（暂无）";
  }
  box.append(lbl, val);
  return box;
}

function buildAffinityEditorBar(
  u,
  affCfg = {},
  { compact = false, onUpdated = null, readOnly = false } = {}
) {
  const affMin = Number.isFinite(Number(affCfg.min_score))
    ? Number(affCfg.min_score)
    : 0;
  const affMax = Number.isFinite(Number(affCfg.max_score))
    ? Number(affCfg.max_score)
    : 120;
  const affScore = Number.isFinite(Number(u.affinity_score))
    ? Number(u.affinity_score)
    : 20;
  const affTier = String(u.affinity_tier || "stranger");
  const affLabel = String(u.affinity_tier_label || "路人");
  const affLocked = Boolean(u.affinity_locked);

  const affBar = document.createElement("div");
  affBar.className = compact ? "affinity-bar is-compact" : "affinity-bar";

  const affLeft = document.createElement("div");
  affLeft.className = "affinity-info";
  const tierBadge = document.createElement("span");
  tierBadge.className = `pill affinity-badge affinity-tier-${affTier}`;
  tierBadge.textContent = `${affLabel} · ${affScore}/${affMax}`;
  affLeft.appendChild(tierBadge);
  const lockBadge = document.createElement("span");
  lockBadge.className = "pill mono affinity-lock-badge";
  lockBadge.textContent = "已锁定";
  if (!affLocked) {
    lockBadge.classList.add("hidden");
  }
  affLeft.appendChild(lockBadge);

  if (
    readOnly ||
    Boolean(u?.read_only) ||
    (state.activePage === "chats" && Boolean(state.chatReplayRunId))
  ) {
    affBar.appendChild(affLeft);
    return affBar;
  }

  const affControls = document.createElement("div");
  affControls.className = "affinity-controls";
  const scoreInput = document.createElement("input");
  scoreInput.type = "number";
  scoreInput.className = "affinity-score-input mono";
  scoreInput.min = String(affMin);
  scoreInput.max = String(affMax);
  scoreInput.step = "1";
  scoreInput.value = String(affScore);
  scoreInput.setAttribute("aria-label", `用户 ${u.user_id} 好感度分数`);

  const lockLabel = document.createElement("label");
  lockLabel.className = "affinity-lock-label";
  const lockInput = document.createElement("input");
  lockInput.type = "checkbox";
  lockInput.checked = affLocked;
  const lockText = document.createElement("span");
  lockText.textContent = "锁定";
  lockLabel.append(lockInput, lockText);

  const saveBtn = document.createElement("button");
  saveBtn.type = "button";
  saveBtn.className = "btn btn-sm btn-secondary";
  saveBtn.textContent = "保存";
  saveBtn.addEventListener("click", async () => {
    const rawScore = String(scoreInput.value || "").trim();
    const parsedScore = /^-?\d+$/.test(rawScore)
      ? Number.parseInt(rawScore, 10)
      : Number.NaN;
    if (
      !Number.isInteger(parsedScore) ||
      parsedScore < affMin ||
      parsedScore > affMax
    ) {
      showToast(`好感度分值须为 ${affMin}~${affMax} 的整数。`, "danger");
      return;
    }
    saveBtn.disabled = true;
    try {
      const resp = await apiFetch(
        `/api/memories/users/${encodeURIComponent(u.user_id)}/affinity`,
        {
          method: "PUT",
          body: JSON.stringify({
            affinity_score: parsedScore,
            affinity_locked: Boolean(lockInput.checked),
          }),
        }
      );
      const payload = resp.data || {};
      if (resp.status === 401) {
        openAuthModal("请输入访问令牌以修改用户好感度。");
        return;
      }
      if (!resp.ok) {
        showToast(payload.detail || "保存好感度失败。", "danger");
        return;
      }
      u.affinity_score = payload.affinity_score;
      u.affinity_tier = payload.affinity_tier;
      u.affinity_tier_label = payload.affinity_tier_label;
      u.affinity_locked = Boolean(payload.affinity_locked);
      u.affinity_updated_at = payload.affinity_updated_at ?? null;
      tierBadge.className = `pill affinity-badge affinity-tier-${u.affinity_tier}`;
      tierBadge.textContent = `${u.affinity_tier_label} · ${u.affinity_score}/${affMax}`;
      lockBadge.classList.toggle("hidden", !u.affinity_locked);
      scoreInput.value = String(u.affinity_score);
      lockInput.checked = u.affinity_locked;
      if (typeof onUpdated === "function") {
        onUpdated(payload);
      }
      showToast(
        `已更新用户 ${u.user_id} 好感度：${u.affinity_tier_label} (${u.affinity_score})`,
        "success"
      );
    } catch (err) {
      showToast(
        `保存好感度失败：${err instanceof Error ? err.message : String(err)}`,
        "danger"
      );
    } finally {
      saveBtn.disabled = false;
    }
  });

  affControls.append(scoreInput, lockLabel, saveBtn);
  affBar.append(affLeft, affControls);
  return affBar;
}

function normalizeKnownGroupName(rawName, groupId) {
  const gid = String(groupId || "").trim();
  const name = String(rawName || "").trim();
  if (!name || name === gid || (gid && name === `群 ${gid}`)) return "";
  return name;
}

function getKnownGroupDisplayName(groupId) {
  const gid = String(groupId || "").trim();
  if (!gid) return "";
  const memData = state.memoriesData;
  if (memData && typeof memData === "object") {
    const fromMap = normalizeKnownGroupName(memData.group_names?.[gid], gid);
    if (fromMap) return fromMap;
    if (Array.isArray(memData.available_groups)) {
      const avail = memData.available_groups.find(
        (g) => String(g?.group_id || "").trim() === gid
      );
      const fromAvail = normalizeKnownGroupName(avail?.group_name, gid);
      if (fromAvail) return fromAvail;
    }
    if (Array.isArray(memData.groups)) {
      const grp = memData.groups.find(
        (g) => String(g?.group_id || "").trim() === gid
      );
      const fromGrp = normalizeKnownGroupName(grp?.group_name, gid);
      if (fromGrp) return fromGrp;
    }
  }
  const sess = (state.chatSessions || []).find(
    (s) => s.chat_type === "group" && String(s.group_id || "").trim() === gid
  );
  const fromSess = normalizeKnownGroupName(sess?.display_name, gid);
  if (fromSess) return fromSess;
  return "";
}

function formatMemoryGroupOptionLabel(groupId) {
  const gid = String(groupId || "").trim();
  if (!gid) return "";
  const knownName = getKnownGroupDisplayName(gid);
  return knownName ? `${knownName} (${gid})` : `群 ${gid}`;
}

function makeMemoryGroupBadge(groupId) {
  const gid = String(groupId || "").trim();
  const knownName = getKnownGroupDisplayName(gid);
  const badge = makeDiaryBadge(
    knownName || `群 ${gid}`,
    knownName ? "pill" : "pill mono"
  );
  badge.title = `群 ${gid}`;
  return badge;
}

function buildMemoryGroupIdentity(groupId, explicitName = "") {
  const gid = String(groupId || "").trim();
  const knownName =
    normalizeKnownGroupName(explicitName, gid) || getKnownGroupDisplayName(gid);
  const identity = document.createElement("div");
  identity.className = "memory-group-identity";

  const avatar = document.createElement("img");
  avatar.className = "memory-group-avatar";
  avatar.alt = knownName || gid;
  bindAvatarImgSrc(avatar, "group", gid);
  identity.appendChild(avatar);

  const title = document.createElement("strong");
  title.className = knownName ? "" : "mono";
  title.textContent = knownName || `群聊 ${gid}`;
  identity.appendChild(title);

  if (knownName && gid) {
    identity.appendChild(makeDiaryBadge(gid, "pill mono"));
  }
  return identity;
}

function renderMemoryGroupPills(data) {
  const host = els.memoryGroupPills;
  if (!host) return;
  host.textContent = "";
  const avail = Array.isArray(data?.available_groups) ? data.available_groups : [];
  if (avail.length === 0) {
    host.classList.add("hidden");
    return;
  }
  host.classList.remove("hidden");
  const currentGid = els.memoryGroupFilter?.value || "";

  const makePill = (gid, labelText, countText, hasProfile, titleText = "") => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "memory-group-pill";
    btn.dataset.groupId = gid;
    if (titleText) {
      btn.title = titleText;
    }
    const isActive = currentGid === gid;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-pressed", String(isActive));
    if (gid) {
      const avatar = document.createElement("img");
      avatar.className = "memory-group-pill-avatar";
      avatar.alt = labelText || gid;
      bindAvatarImgSrc(avatar, "group", gid);
      btn.appendChild(avatar);
    }
    if (hasProfile) {
      const dot = document.createElement("span");
      dot.className = "memory-group-pill-dot";
      dot.title = "已生成群画像";
      btn.appendChild(dot);
    }
    const lbl = document.createElement("span");
    lbl.textContent = labelText;
    btn.appendChild(lbl);
    if (countText) {
      const cnt = document.createElement("span");
      cnt.className = "memory-group-pill-count mono";
      cnt.textContent = countText;
      btn.appendChild(cnt);
    }
    btn.addEventListener("click", () => {
      if (!els.memoryGroupFilter) return;
      if (gid && !Array.from(els.memoryGroupFilter.options).some((o) => o.value === gid)) {
        const opt = document.createElement("option");
        opt.value = gid;
        opt.textContent = formatMemoryGroupOptionLabel(gid);
        els.memoryGroupFilter.appendChild(opt);
      }
      if (els.memoryGroupFilter.value === gid) return;
      els.memoryGroupFilter.value = gid;
      void loadMemories();
    });
    return btn;
  };

  host.appendChild(makePill("", "全部", `${avail.length}群`, false));
  for (const g of avail) {
    const gid = String(g.group_id || "").trim();
    if (!gid) continue;
    const knownName =
      normalizeKnownGroupName(g.group_name, gid) || getKnownGroupDisplayName(gid);
    const label = knownName || `群 ${gid}`;
    const titleText = knownName ? `${knownName} (${gid})` : `群 ${gid}`;
    const countText = Number(g.msg_count || 0) > 0 ? `${g.msg_count}条` : "";
    host.appendChild(
      makePill(gid, label, countText, Boolean(g.has_profile), titleText)
    );
  }
}

function buildMemoryUserCard(u, affCfg, { groupScoped = false } = {}) {
  const card = document.createElement("article");
  card.className = "memory-card memory-member-card";
  const briefText =
    u.brief_profile && String(u.brief_profile).trim()
      ? String(u.brief_profile).trim()
      : "";
  const detailedText =
    !groupScoped && u.detailed_profile && String(u.detailed_profile).trim()
      ? String(u.detailed_profile).trim()
      : "";
  const hasRel = hasRelationshipSlot(briefText);
  if (hasRel) {
    card.classList.add("has-relationship-slot");
  }

  const head = document.createElement("div");
  head.className = "memory-member-head";

  const identity = document.createElement("div");
  identity.className = "memory-member-identity";

  const avatar = document.createElement("img");
  avatar.className = "memory-member-avatar";
  avatar.alt = u.group_latest_name || u.user_id || "";
  bindAvatarImgSrc(avatar, "user", u.user_id);
  identity.appendChild(avatar);

  const displayName =
    (u.group_latest_name && String(u.group_latest_name).trim()) || "";
  const title = document.createElement("strong");
  title.className = displayName ? "" : "mono";
  title.textContent = displayName || `用户 ${u.user_id}`;
  identity.appendChild(title);
  if (u.is_bot === true) {
    identity.appendChild(makeDiaryBadge("机器人", "pill bot-identity-badge"));
  }
  if (displayName) {
    identity.appendChild(makeDiaryBadge(u.user_id, "pill mono"));
  }

  const aliases = Array.isArray(u.aliases) ? u.aliases : [];
  for (const alias of aliases) {
    if (alias && alias !== displayName) {
      identity.appendChild(makeDiaryBadge(alias, "sticker-chip"));
    }
  }
  if (Number.isFinite(Number(u.group_msg_count))) {
    identity.appendChild(
      makeDiaryBadge(`本群 ${u.group_msg_count} 条`, "pill mono")
    );
  }

  const rightMeta = document.createElement("div");
  rightMeta.className = "diary-meta-row";
  if (hasRel) {
    rightMeta.appendChild(
      makeDiaryBadge("含【跟我相处】", "pill memory-member-rel-badge")
    );
  }
  const tsVal = u.updated_at || u.group_last_active_at || 0;
  if (tsVal > 0) {
    const ts = document.createElement("span");
    ts.className = "diary-item-meta mono";
    ts.textContent = u.updated_at
      ? `画像更新 ${formatBindingTimestamp(u.updated_at)}`
      : `最近活跃 ${formatBindingTimestamp(u.group_last_active_at)}`;
    rightMeta.appendChild(ts);
  }
  head.append(identity, rightMeta);
  card.appendChild(head);

  card.appendChild(buildAffinityEditorBar(u, affCfg));

  const hasLegacyPublic = Boolean(
    (u.interaction_style && String(u.interaction_style).trim()) ||
      (u.topic_preferences && String(u.topic_preferences).trim()) ||
      (u.relationship && String(u.relationship).trim())
  );
  const legacyPrivate =
    !groupScoped && u.private_notes && String(u.private_notes).trim()
      ? String(u.private_notes).trim()
      : "";

  const profileLimits = state.memoriesData?.profile_limits || {};
  const briefLimit =
    Number(profileLimits.brief_max_chars) > 0
      ? Number(profileLimits.brief_max_chars)
      : 160;
  const detailedLimit =
    Number(profileLimits.detailed_max_chars) > 0
      ? Number(profileLimits.detailed_max_chars)
      : 800;

  if (briefText || detailedText) {
    if (briefText) {
      card.appendChild(
        makeProfileField(`群聊精简版（公开 ≤${briefLimit}字）`, briefText, "", {
          structured: true,
        })
      );
    } else {
      const hint = document.createElement("div");
      hint.className = "profile-empty-hint";
      hint.textContent = "暂未沉淀群聊公开画像（发言较少或尚未到 04:00 合成）。";
      card.appendChild(hint);
    }
    if (detailedText) {
      card.appendChild(
        makeProfileField(
          `私聊详细版（私密 ≤${detailedLimit}字）`,
          detailedText,
          "memory-private-box",
          { structured: true }
        )
      );
    } else if (legacyPrivate) {
      card.appendChild(
        makeProfileField("私聊专属备注", legacyPrivate, "memory-private-box")
      );
    }
  } else if (hasLegacyPublic || legacyPrivate) {
    if (hasLegacyPublic) {
      const grid = document.createElement("div");
      grid.className = "memory-profile-grid";
      grid.append(
        makeProfileField("互动风格", u.interaction_style),
        makeProfileField("话题偏好", u.topic_preferences),
        makeProfileField("关系定位", u.relationship)
      );
      card.appendChild(grid);
    }
    if (legacyPrivate) {
      card.appendChild(
        makeProfileField("私聊专属备注", legacyPrivate, "memory-private-box")
      );
    }
  } else {
    const hint = document.createElement("div");
    hint.className = "profile-empty-hint";
    hint.textContent = "暂未沉淀画像（发言较少或尚未到 04:00 合成）。";
    card.appendChild(hint);
  }

  return card;
}

function jumpToMemories({ tab = "groups", groupId = "", userId = "" } = {}) {
  closeChatMemberPopover();
  state.memoriesSubTab = tab;
  if (els.memoryQueryFilter) {
    els.memoryQueryFilter.value = "";
  }
  if (els.memoryGroupFilter) {
    const gid = String(groupId || "").trim();
    if (gid && !Array.from(els.memoryGroupFilter.options).some((o) => o.value === gid)) {
      const opt = document.createElement("option");
      opt.value = gid;
      opt.textContent = formatMemoryGroupOptionLabel(gid);
      els.memoryGroupFilter.appendChild(opt);
    }
    els.memoryGroupFilter.value = gid;
  }
  if (els.memoryUserFilter) {
    const uid = String(userId || "").trim();
    if (uid && !Array.from(els.memoryUserFilter.options).some((o) => o.value === uid)) {
      const opt = document.createElement("option");
      opt.value = uid;
      opt.textContent = `用户 ${uid}`;
      els.memoryUserFilter.appendChild(opt);
    }
    els.memoryUserFilter.value = uid;
  }
  applyMemoriesSubTabDom();
  if (state.activePage === "memories") {
    void loadMemories();
  } else {
    switchPage("memories");
  }
}

function renderMemories() {
  applyMemoriesSubTabDom();
  const data = state.memoriesData;
  if (!data) return;

  if (els.memoryGroupFilter && els.memoryGroupFilter.options) {
    for (const opt of Array.from(els.memoryGroupFilter.options)) {
      if (opt.value) {
        opt.textContent = formatMemoryGroupOptionLabel(opt.value);
      }
    }
  }
  renderMemoryGroupPills(data);
  const selectedGid = els.memoryGroupFilter?.value || "";
  const affCfg = data.affinity_config || {};

  const counts = data.counts || {};
  if (els.memoryCountBadge) {
    els.memoryCountBadge.textContent = `活跃 ${counts.active_items ?? 0} · 群画像 ${
      counts.groups_count ?? 0
    } · 黑话 ${counts.jargon_count ?? 0} · 用户 ${counts.users_count ?? 0}`;
  }
  if (els.memoriesTabItems) {
    els.memoriesTabItems.textContent = `长期记忆条目 (${(data.items || []).length})`;
  }
  if (els.memoriesTabGroups) {
    els.memoriesTabGroups.textContent = `群聊画像 (${(data.groups || []).length})`;
  }
  if (els.memoriesTabJargon) {
    els.memoriesTabJargon.textContent = `群黑话词典 (${(data.jargon || []).length})`;
  }
  if (els.memoriesTabUsers) {
    els.memoriesTabUsers.textContent = `用户画像 (${(data.users || []).length})`;
  }

  if (!els.memoriesList) return;
  els.memoriesList.textContent = "";

  if (data.enabled === false) {
    const warn = document.createElement("div");
    warn.className = "banner banner-info";
    warn.textContent =
      "当前配置未启用长期记忆模块（memory.enabled = false），以下展示已保存的历史只读数据。";
    els.memoriesList.appendChild(warn);
  }

  const tab = state.memoriesSubTab;
  const frag = document.createDocumentFragment();

  if (tab === "items") {
    const items = Array.isArray(data.items) ? data.items : [];
    if (items.length === 0) {
      const empty = document.createElement("div");
      empty.className = "loading-state";
      empty.textContent = "暂无匹配的长期记忆条目。";
      els.memoriesList.appendChild(empty);
      return;
    }
    for (const item of items) {
      const card = document.createElement("article");
      card.className = "memory-card";

      const top = document.createElement("div");
      top.className = "diary-meta-row";
      const left = document.createElement("div");
      left.className = "diary-meta-row";
      const kindMeta = MEMORY_KIND_META[item.kind] || {
        label: item.kind || "未知",
        cls: "persona-badge",
      };
      const visMeta = MEMORY_VIS_META[item.visibility] || {
        label: item.visibility || "未知",
        cls: "pill",
      };
      left.append(
        makeDiaryBadge(`#${item.id}`, "pill mono"),
        makeDiaryBadge(kindMeta.label, kindMeta.cls),
        makeDiaryBadge(visMeta.label, visMeta.cls),
        makeDiaryBadge(
          item.status === "superseded" ? "已更替" : "活跃",
          item.status === "superseded"
            ? "persona-badge"
            : "persona-badge badge-success"
        )
      );
      if (item.source_group_id) {
        left.appendChild(makeMemoryGroupBadge(item.source_group_id));
      }
      if (item.owner_user_id) {
        left.appendChild(makeDiaryBadge(`用户 ${item.owner_user_id}`, "pill mono"));
      }
      if (item.event_time) {
        left.appendChild(makeDiaryBadge(`时间：${item.event_time}`, "pill"));
      }
      top.appendChild(left);

      const body = document.createElement("p");
      body.className = "memory-content";
      body.textContent = item.content || "";

      const foot = document.createElement("div");
      foot.className = "memory-meta-foot";
      foot.append(
        makeDiaryBadge(
          `置信度 ${Math.round(Number(item.confidence || 0) * 100)}%`,
          "pill mono"
        ),
        makeDiaryBadge(`证据 ×${item.evidence_count ?? 1}`, "pill mono"),
        makeDiaryBadge(
          item.has_embedding ? "已向量化" : "未向量化",
          item.has_embedding ? "persona-badge badge-success" : "pill"
        )
      );
      if (item.superseded_by) {
        foot.appendChild(
          makeDiaryBadge(`被 #${item.superseded_by} 更替`, "pill mono")
        );
      }
      const ts = document.createElement("span");
      ts.className = "mono";
      ts.textContent = `更新于 ${formatBindingTimestamp(item.updated_at)}`;
      foot.appendChild(ts);

      card.append(top, body, foot);
      frag.appendChild(card);
    }
  } else if (tab === "groups") {
    const groups = Array.isArray(data.groups) ? data.groups : [];
    const buildGroupProfileCard = (g) => {
      const card = document.createElement("article");
      card.className = "memory-card";
      const head = document.createElement("div");
      head.className = "diary-meta-row";
      const left = buildMemoryGroupIdentity(g.group_id, g.group_name);
      const headRight = document.createElement("div");
      headRight.className = "diary-meta-row";
      const ts = document.createElement("span");
      ts.className = "diary-item-meta mono";
      ts.textContent = `更新于 ${formatBindingTimestamp(g.updated_at)}`;
      const btnProfileTrace = document.createElement("button");
      btnProfileTrace.type = "button";
      btnProfileTrace.className = "btn btn-secondary btn-xs bg-trace-trigger-btn";
      btnProfileTrace.dataset.bgTraceProfile = `group:${g.group_id}`;
      btnProfileTrace.textContent = "画像 Trace";
      btnProfileTrace.addEventListener("click", () => {
        void openProfileTraceModal(`group:${g.group_id}`, {
          label: g.group_name ? `${g.group_name} (${g.group_id})` : `群 ${g.group_id}`,
        });
      });
      headRight.append(ts, btnProfileTrace);
      head.append(left, headRight);

      const summaryText =
        g.summary && String(g.summary).trim() ? String(g.summary).trim() : "";
      if (summaryText) {
        const summaryBox = document.createElement("div");
        summaryBox.className = "memory-summary-block";
        renderStructuredProfile(summaryBox, summaryText);
        card.append(head, summaryBox);
      } else {
        const grid = document.createElement("div");
        grid.className = "memory-profile-grid";
        grid.append(
          makeProfileField("互动风格", g.interaction_style),
          makeProfileField("高频话题", g.frequent_topics),
          makeProfileField("雷区与边界", g.taboos_and_boundaries),
          makeProfileField("成员印象备注", g.member_notes)
        );
        card.append(head, grid);
      }
      return card;
    };

    if (selectedGid) {
      if (groups.length > 0) {
        for (const g of groups) {
          frag.appendChild(buildGroupProfileCard(g));
        }
      } else {
        const placeholder = document.createElement("article");
        placeholder.className = "memory-card";
        const head = document.createElement("div");
        head.className = "diary-meta-row";
        head.appendChild(buildMemoryGroupIdentity(selectedGid));
        const btnEmptyProfileTrace = document.createElement("button");
        btnEmptyProfileTrace.type = "button";
        btnEmptyProfileTrace.className = "btn btn-secondary btn-xs bg-trace-trigger-btn";
        btnEmptyProfileTrace.dataset.bgTraceProfile = `group:${selectedGid}`;
        btnEmptyProfileTrace.textContent = "画像 Trace";
        btnEmptyProfileTrace.addEventListener("click", () => {
          void openProfileTraceModal(`group:${selectedGid}`, {
            label: `群 ${selectedGid}`,
          });
        });
        head.appendChild(btnEmptyProfileTrace);
        const hint = document.createElement("div");
        hint.className = "profile-empty-hint";
        hint.textContent = "该群暂未沉淀群聊画像（消息较少或尚未到 04:00 合成）。";
        placeholder.append(head, hint);
        frag.appendChild(placeholder);
      }

      const allMembers = Array.isArray(data.users) ? data.users : [];
      const backendStats =
        data.group_member_stats && typeof data.group_member_stats === "object"
          ? data.group_member_stats
          : null;
      const totalMemberCount =
        backendStats && Number.isFinite(Number(backendStats.total))
          ? Number(backendStats.total)
          : allMembers.length;
      const profiledCount =
        backendStats && Number.isFinite(Number(backendStats.profiled))
          ? Number(backendStats.profiled)
          : allMembers.filter((u) => Boolean(u.has_profile)).length;
      const filteredMembers = allMembers.filter((u) => {
        if (state.memoriesGroupOnlyProfiled && !u.has_profile) return false;
        if (state.memoriesGroupOnlyRel && !hasRelationshipSlot(u.brief_profile)) {
          return false;
        }
        return true;
      });

      const membersSection = document.createElement("div");
      membersSection.className = "memory-group-members-section";

      const membersHead = document.createElement("div");
      membersHead.className = "memory-group-members-head";
      const titleBox = document.createElement("div");
      titleBox.className = "memory-group-members-title";
      const titleSpan = document.createElement("span");
      titleSpan.textContent = "本群成员画像";
      const statBadge = makeDiaryBadge(
        `已沉淀 ${profiledCount} / 共 ${totalMemberCount} 人`,
        "pill mono"
      );
      titleBox.append(titleSpan, statBadge);

      const toggles = document.createElement("div");
      toggles.className = "memory-group-members-toggles";

      const onlyProfiledLabel = document.createElement("label");
      onlyProfiledLabel.className = "sticker-toggle-label";
      const onlyProfiledInput = document.createElement("input");
      onlyProfiledInput.type = "checkbox";
      onlyProfiledInput.id = "memory-group-only-profiled";
      onlyProfiledInput.checked = Boolean(state.memoriesGroupOnlyProfiled);
      onlyProfiledInput.addEventListener("change", () => {
        state.memoriesGroupOnlyProfiled = onlyProfiledInput.checked;
        renderMemories();
      });
      const onlyProfiledText = document.createElement("span");
      onlyProfiledText.textContent = "仅看有画像";
      onlyProfiledLabel.append(onlyProfiledInput, onlyProfiledText);

      const onlyRelLabel = document.createElement("label");
      onlyRelLabel.className = "sticker-toggle-label";
      const onlyRelInput = document.createElement("input");
      onlyRelInput.type = "checkbox";
      onlyRelInput.id = "memory-group-only-rel";
      onlyRelInput.checked = Boolean(state.memoriesGroupOnlyRel);
      onlyRelInput.addEventListener("change", () => {
        state.memoriesGroupOnlyRel = onlyRelInput.checked;
        renderMemories();
      });
      const onlyRelText = document.createElement("span");
      onlyRelText.textContent = "仅看含【跟我相处】";
      onlyRelLabel.append(onlyRelInput, onlyRelText);

      toggles.append(onlyProfiledLabel, onlyRelLabel);
      membersHead.append(titleBox, toggles);
      membersSection.appendChild(membersHead);

      if (filteredMembers.length === 0) {
        const empty = document.createElement("div");
        empty.className = "loading-state";
        empty.textContent =
          allMembers.length === 0
            ? "该群暂无真实群友发言记录。"
            : "当前过滤条件下暂无匹配成员（可取消勾选“仅看有画像”查看全部发言成员）。";
        membersSection.appendChild(empty);
      } else {
        for (const u of filteredMembers) {
          membersSection.appendChild(
            buildMemoryUserCard(u, affCfg, { groupScoped: true })
          );
        }
      }
      frag.appendChild(membersSection);
    } else {
      if (groups.length === 0) {
        const empty = document.createElement("div");
        empty.className = "loading-state";
        empty.textContent = "暂无匹配的群聊画像。";
        els.memoriesList.appendChild(empty);
        return;
      }
      for (const g of groups) {
        frag.appendChild(buildGroupProfileCard(g));
      }
    }
  } else if (tab === "jargon") {
    const jargon = Array.isArray(data.jargon) ? data.jargon : [];
    const buildKbBanner = () => {
      const kbBanner = document.createElement("div");
      kbBanner.className = "jargon-kb-banner";
      const kbHint = document.createElement("span");
      kbHint.textContent =
        "群黑话词条由知识库（KB）统一核实与维护，可前往知识库页面查看证据详情或手工编辑。";
      const kbJumpBtn = document.createElement("button");
      kbJumpBtn.type = "button";
      kbJumpBtn.className = "btn btn-secondary btn-sm";
      kbJumpBtn.textContent = "前往知识库管理";
      kbJumpBtn.addEventListener("click", () => {
        if (typeof switchPage === "function") switchPage("kb");
      });
      kbBanner.append(kbHint, kbJumpBtn);
      return kbBanner;
    };

    if (jargon.length === 0) {
      const empty = document.createElement("div");
      empty.className = "loading-state";
      empty.textContent = "暂无匹配的群黑话词条。";
      frag.append(empty, buildKbBanner());
      els.memoriesList.appendChild(frag);
      return;
    }
    for (const j of jargon) {
      const card = document.createElement("article");
      card.className = "memory-card";
      const top = document.createElement("div");
      top.className = "diary-meta-row";
      const left = document.createElement("div");
      left.className = "diary-meta-row";
      const termEl = document.createElement("strong");
      termEl.textContent = j.term || "";
      left.append(termEl, makeMemoryGroupBadge(j.group_id));
      const right = document.createElement("div");
      right.className = "diary-meta-row";
      const badges =
        typeof formatJargonBadges === "function"
          ? formatJargonBadges(j)
          : [
              {
                text: `置信度 ${Math.round(Number(j.confidence || 0) * 100)}%`,
                cls: "pill mono",
              },
              { text: `证据 ×${j.evidence_count ?? 1}`, cls: "pill mono" },
            ];
      for (const b of badges) {
        right.appendChild(makeDiaryBadge(b.text, b.cls));
      }
      right.appendChild(
        makeDiaryBadge(formatBindingTimestamp(j.updated_at), "pill mono")
      );
      if (j.source === "kb" || typeof j.verified === "boolean") {
        const cardKbBtn = document.createElement("button");
        cardKbBtn.type = "button";
        cardKbBtn.className = "btn btn-secondary btn-sm";
        cardKbBtn.textContent = "知识库";
        cardKbBtn.addEventListener("click", () => {
          if (typeof switchPage === "function") switchPage("kb");
        });
        right.appendChild(cardKbBtn);
      }
      top.append(left, right);

      const meaning = document.createElement("p");
      meaning.className = "memory-content";
      meaning.textContent = j.meaning || "";
      card.append(top, meaning);
      frag.appendChild(card);
    }
    frag.appendChild(buildKbBanner());
  } else if (tab === "users") {
    const users = Array.isArray(data.users) ? data.users : [];
    if (users.length === 0) {
      const empty = document.createElement("div");
      empty.className = "loading-state";
      empty.textContent = selectedGid
        ? "该群暂无匹配的发言成员画像。"
        : "暂无匹配的用户画像。";
      els.memoriesList.appendChild(empty);
      return;
    }
    for (const u of users) {
      frag.appendChild(
        buildMemoryUserCard(u, affCfg, { groupScoped: Boolean(selectedGid) })
      );
    }
  }

  els.memoriesList.appendChild(frag);
}

async function loadMemories(opts) {
  const prefetchedRes = opts?.prefetchedRes ?? null;
  const reqSeq = ++state.memoriesReqSeq;
  if (!state.memoriesLoaded && !state.memoriesData && els.memoriesList && !prefetchedRes) {
    els.memoriesList.textContent = "";
    const loading = document.createElement("div");
    loading.className = "loading-state";
    loading.textContent = "正在加载长期记忆库...";
    els.memoriesList.appendChild(loading);
  }
  try {
    const params = new URLSearchParams({ limit: "100" });
    const status = els.memoryStatusFilter?.value || "active";
    const kind = els.memoryKindFilter?.value || "";
    const groupId = els.memoryGroupFilter?.value || "";
    const userId = els.memoryUserFilter?.value || "";
    const q = els.memoryQueryFilter?.value.trim() || "";
    if (status) params.set("status", status);
    if (kind) params.set("kind", kind);
    if (groupId) params.set("group_id", groupId);
    if (userId) params.set("user_id", userId);
    if (q) params.set("q", q);

    let res;
    if (prefetchedRes && !prefetchedRes.__error) {
      res = prefetchedRes;
    } else if (prefetchedRes && prefetchedRes.__error) {
      throw prefetchedRes.__error;
    } else {
      res = await apiFetch(`/api/memories?${params.toString()}`);
    }
    if (reqSeq !== state.memoriesReqSeq) return;
    const data = res.data || {};
    if (res.status === 401) {
      openAuthModal("请输入访问令牌以查看长期记忆库。");
      return;
    }
    if (!res.ok) {
      showToast(data.detail || "加载长期记忆库失败。", "danger");
      return;
    }
    state.memoriesData = data;
    state.memoriesLoaded = true;
    const opts = data.filter_options || {};
    syncSelectOptions(
      els.memoryGroupFilter,
      Array.isArray(opts.group_ids) ? opts.group_ids : [],
      "全部群聊",
      "群",
      formatMemoryGroupOptionLabel
    );
    syncSelectOptions(
      els.memoryUserFilter,
      Array.isArray(opts.user_ids) ? opts.user_ids : [],
      "全部用户",
      "用户"
    );
    renderMemories();
  } catch (err) {
    if (reqSeq !== state.memoriesReqSeq) return;
    showToast(
      `加载长期记忆库失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  }
}

/* ---------- QQ Chatroom Replay & 4-Stage Trace Inspector ---------- */

const AVATAR_CACHE_MAX_SIZE = 256;
const MEDIA_CACHE_MAX_SIZE = 200;

function clearAvatarCache() {
  for (const objUrl of state.avatarCache.values()) {
    URL.revokeObjectURL(objUrl);
  }
  state.avatarCache.clear();
  state.avatarInflight.clear();
}

function clearMediaCache() {
  closeChatMediaLightbox();
  for (const objUrl of state.mediaCache.values()) {
    URL.revokeObjectURL(objUrl);
  }
  state.mediaCache.clear();
  state.mediaInflight.clear();
}

function bindMediaImgSrc(imgEl, mediaKey, url, onFallback) {
  imgEl.dataset.mediaKey = mediaKey;
  const token = getAuthToken();
  if (!token) {
    imgEl.onerror = () => {
      if (imgEl.dataset.mediaKey === mediaKey && typeof onFallback === "function") {
        onFallback();
      }
    };
    imgEl.src = url;
    return;
  }
  const cached = state.mediaCache.get(mediaKey);
  if (cached) {
    state.mediaCache.delete(mediaKey);
    state.mediaCache.set(mediaKey, cached);
    imgEl.src = cached;
    return;
  }
  let inflight = state.mediaInflight.get(mediaKey);
  if (!inflight) {
    const authSnapshot = token;
    inflight = fetch(url, { headers: { Authorization: `Bearer ${authSnapshot}` } })
      .then((resp) => (resp.ok ? resp.blob() : null))
      .then((blob) => {
        if (!blob || getAuthToken() !== authSnapshot) return null;
        const existing = state.mediaCache.get(mediaKey);
        if (existing) {
          state.mediaCache.delete(mediaKey);
          state.mediaCache.set(mediaKey, existing);
          return existing;
        }
        const objUrl = URL.createObjectURL(blob);
        state.mediaCache.set(mediaKey, objUrl);
        while (state.mediaCache.size > MEDIA_CACHE_MAX_SIZE) {
          const oldestKey = state.mediaCache.keys().next().value;
          const oldestUrl = state.mediaCache.get(oldestKey);
          state.mediaCache.delete(oldestKey);
          if (oldestUrl) URL.revokeObjectURL(oldestUrl);
        }
        return objUrl;
      })
      .catch(() => null)
      .finally(() => {
        if (state.mediaInflight.get(mediaKey) === inflight) {
          state.mediaInflight.delete(mediaKey);
        }
      });
    state.mediaInflight.set(mediaKey, inflight);
  }
  inflight.then((objUrl) => {
    if (imgEl.dataset.mediaKey !== mediaKey) return;
    if (objUrl) {
      imgEl.src = objUrl;
    } else if (typeof onFallback === "function") {
      onFallback();
    }
  });
}

function closeChatMediaLightbox() {
  if (!els.chatMediaLightbox) return;
  els.chatMediaLightbox.classList.add("hidden");
  if (els.chatLightboxImg) {
    els.chatLightboxImg.removeAttribute("src");
    els.chatLightboxImg.alt = "";
  }
  if (els.chatLightboxMeta) els.chatLightboxMeta.textContent = "";
}

function openChatMediaLightbox(src, { caption = "", label = "" } = {}) {
  if (!els.chatMediaLightbox || !els.chatLightboxImg || !src) return;
  els.chatLightboxImg.src = src;
  els.chatLightboxImg.alt = caption || label || "图片预览";
  if (els.chatLightboxMeta) {
    els.chatLightboxMeta.textContent = "";
    if (label) els.chatLightboxMeta.appendChild(makeChatBadge(label));
    if (caption) {
      const capSpan = document.createElement("span");
      capSpan.textContent = caption;
      els.chatLightboxMeta.appendChild(capSpan);
    }
  }
  els.chatMediaLightbox.classList.remove("hidden");
}

const CHAT_SESSIONS_W_KEY = "spectra_chat_sessions_w";
const CHAT_DRAWER_W_KEY = "spectra_chat_drawer_w";
const CHAT_SESSIONS_W_DEFAULT = 264;
const CHAT_DRAWER_W_DEFAULT = 440;
const CHAT_SESSIONS_W_MIN = 180;
const CHAT_SESSIONS_W_MAX = 480;
const CHAT_DRAWER_W_MIN = 300;
const CHAT_DRAWER_W_MAX = 760;
const CHAT_STREAM_MIN_W = 320;

function readCssPxVar(el, varName, fallback) {
  if (!el) return fallback;
  const raw = el.style.getPropertyValue(varName) || getComputedStyle(el).getPropertyValue(varName);
  const parsed = Number.parseFloat(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function clampChatColumnWidth(side, desiredPx) {
  const ws = els.chatWorkspace;
  const totalW = ws ? ws.clientWidth : 0;
  const drawerOpen =
    els.chatTraceDrawer && !els.chatTraceDrawer.classList.contains("collapsed");
  const resizersW = drawerOpen ? 12 : 6;
  if (side === "left") {
    const otherW = drawerOpen
      ? readCssPxVar(ws, "--chat-drawer-w", CHAT_DRAWER_W_DEFAULT)
      : 0;
    const maxByStream =
      totalW > 0 ? totalW - otherW - CHAT_STREAM_MIN_W - resizersW : CHAT_SESSIONS_W_MAX;
    const hi = Math.max(CHAT_SESSIONS_W_MIN, Math.min(CHAT_SESSIONS_W_MAX, maxByStream));
    return Math.round(Math.max(CHAT_SESSIONS_W_MIN, Math.min(hi, desiredPx)));
  }
  const leftW = readCssPxVar(ws, "--chat-sessions-w", CHAT_SESSIONS_W_DEFAULT);
  const maxByStream =
    totalW > 0 ? totalW - leftW - CHAT_STREAM_MIN_W - resizersW : CHAT_DRAWER_W_MAX;
  const hi = Math.max(CHAT_DRAWER_W_MIN, Math.min(CHAT_DRAWER_W_MAX, maxByStream));
  return Math.round(Math.max(CHAT_DRAWER_W_MIN, Math.min(hi, desiredPx)));
}

function applyChatColumnWidth(side, widthPx, persist = false) {
  if (!els.chatWorkspace) return;
  const clamped = clampChatColumnWidth(side, widthPx);
  const varName = side === "left" ? "--chat-sessions-w" : "--chat-drawer-w";
  els.chatWorkspace.style.setProperty(varName, `${clamped}px`);
  if (persist) {
    try {
      localStorage.setItem(
        side === "left" ? CHAT_SESSIONS_W_KEY : CHAT_DRAWER_W_KEY,
        String(clamped)
      );
    } catch {
      // ignore storage errors
    }
  }
}

function reclampChatColumns() {
  if (!els.chatWorkspace || els.chatWorkspace.clientWidth <= 0) return;
  const curLeft = readCssPxVar(
    els.chatWorkspace,
    "--chat-sessions-w",
    CHAT_SESSIONS_W_DEFAULT
  );
  const curRight = readCssPxVar(
    els.chatWorkspace,
    "--chat-drawer-w",
    CHAT_DRAWER_W_DEFAULT
  );
  applyChatColumnWidth("left", curLeft, false);
  applyChatColumnWidth("right", curRight, false);
  // Re-clamp left once more after right is clamped so stream stays >= 320px.
  const nextLeft = readCssPxVar(
    els.chatWorkspace,
    "--chat-sessions-w",
    CHAT_SESSIONS_W_DEFAULT
  );
  applyChatColumnWidth("left", nextLeft, false);
}

function initChatColumnResizers() {
  if (!els.chatWorkspace) return;
  try {
    const savedLeft = Number.parseInt(localStorage.getItem(CHAT_SESSIONS_W_KEY) || "", 10);
    if (Number.isFinite(savedLeft)) applyChatColumnWidth("left", savedLeft, false);
    const savedRight = Number.parseInt(localStorage.getItem(CHAT_DRAWER_W_KEY) || "", 10);
    if (Number.isFinite(savedRight)) applyChatColumnWidth("right", savedRight, false);
  } catch {
    // ignore storage errors
  }

  window.addEventListener("resize", () => {
    if (state.activePage === "chats") {
      reclampChatColumns();
    }
  });

  const attachResizer = (handleEl, side) => {
    if (!handleEl) return;
    handleEl.addEventListener("dblclick", () => {
      const def = side === "left" ? CHAT_SESSIONS_W_DEFAULT : CHAT_DRAWER_W_DEFAULT;
      applyChatColumnWidth(side, def, false);
      try {
        localStorage.removeItem(
          side === "left" ? CHAT_SESSIONS_W_KEY : CHAT_DRAWER_W_KEY
        );
      } catch {
        // ignore storage errors
      }
    });

    handleEl.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      ev.preventDefault();
      const startX = ev.clientX;
      const startW = readCssPxVar(
        els.chatWorkspace,
        side === "left" ? "--chat-sessions-w" : "--chat-drawer-w",
        side === "left" ? CHAT_SESSIONS_W_DEFAULT : CHAT_DRAWER_W_DEFAULT
      );
      let latestW = startW;
      let moved = false;
      let finished = false;
      handleEl.classList.add("is-dragging");
      document.body.classList.add("is-chat-resizing");
      if (typeof handleEl.setPointerCapture === "function") {
        handleEl.setPointerCapture(ev.pointerId);
      }
      const onMove = (moveEv) => {
        const dx = moveEv.clientX - startX;
        if (Math.abs(dx) > 0) moved = true;
        latestW = side === "left" ? startW + dx : startW - dx;
        applyChatColumnWidth(side, latestW, false);
      };
      const finish = (shouldPersist) => {
        if (finished) return;
        finished = true;
        handleEl.classList.remove("is-dragging");
        document.body.classList.remove("is-chat-resizing");
        handleEl.removeEventListener("pointermove", onMove);
        handleEl.removeEventListener("pointerup", onUp);
        handleEl.removeEventListener("pointercancel", onCancel);
        handleEl.removeEventListener("lostpointercapture", onCancel);
        if (shouldPersist && moved) {
          applyChatColumnWidth(side, latestW, true);
        }
      };
      const onUp = () => finish(true);
      const onCancel = () => finish(false);
      handleEl.addEventListener("pointermove", onMove);
      handleEl.addEventListener("pointerup", onUp);
      handleEl.addEventListener("pointercancel", onCancel);
      handleEl.addEventListener("lostpointercapture", onCancel);
    });
  };

  attachResizer(els.chatResizerLeft, "left");
  attachResizer(els.chatResizerRight, "right");
}

function bindAvatarImgSrc(imgEl, kind, targetId) {
  const cid = String(targetId || "").trim() || "unknown";
  const cacheKey = `${kind}:${cid}`;
  imgEl.dataset.avatarKey = cacheKey;
  const url = `/api/avatar/${encodeURIComponent(kind)}/${encodeURIComponent(cid)}`;
  const token = getAuthToken();
  if (!token) {
    imgEl.src = url;
    return;
  }
  const cached = state.avatarCache.get(cacheKey);
  if (cached) {
    state.avatarCache.delete(cacheKey);
    state.avatarCache.set(cacheKey, cached);
    imgEl.src = cached;
    return;
  }
  let inflight = state.avatarInflight.get(cacheKey);
  if (!inflight) {
    const authSnapshot = token;
    inflight = fetch(url, { headers: { Authorization: `Bearer ${authSnapshot}` } })
      .then((resp) => (resp.ok ? resp.blob() : null))
      .then((blob) => {
        if (!blob || getAuthToken() !== authSnapshot) return null;
        const existing = state.avatarCache.get(cacheKey);
        if (existing) {
          state.avatarCache.delete(cacheKey);
          state.avatarCache.set(cacheKey, existing);
          return existing;
        }
        const objUrl = URL.createObjectURL(blob);
        state.avatarCache.set(cacheKey, objUrl);
        while (state.avatarCache.size > AVATAR_CACHE_MAX_SIZE) {
          const oldestKey = state.avatarCache.keys().next().value;
          const oldestUrl = state.avatarCache.get(oldestKey);
          state.avatarCache.delete(oldestKey);
          if (oldestUrl) URL.revokeObjectURL(oldestUrl);
        }
        return objUrl;
      })
      .catch(() => null)
      .finally(() => {
        if (state.avatarInflight.get(cacheKey) === inflight) {
          state.avatarInflight.delete(cacheKey);
        }
      });
    state.avatarInflight.set(cacheKey, inflight);
  }
  inflight.then((objUrl) => {
    if (objUrl && imgEl.dataset.avatarKey === cacheKey) {
      imgEl.src = objUrl;
    }
  });
}

async function copyTextToClipboard(text, label = "内容") {
  const str = String(text ?? "");
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(str);
    } else {
      const ta = document.createElement("textarea");
      ta.value = str;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    showToast(`已复制${label}`, "success");
    return true;
  } catch {
    showToast(`复制${label}失败，请手动选中复制。`, "danger");
    return false;
  }
}

function formatChatTime(ts, short = false) {
  if (ts == null || ts === "") return "";
  const d = typeof ts === "number" ? new Date(ts * 1000) : new Date(String(ts));
  if (Number.isNaN(d.getTime())) return String(ts);
  const pad = (n) => String(n).padStart(2, "0");
  const hhmm = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  const now = new Date();
  const sameDay =
    d.getFullYear() === now.getFullYear() &&
    d.getMonth() === now.getMonth() &&
    d.getDate() === now.getDate();
  if (short) {
    return sameDay ? hhmm : `${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  }
  return sameDay
    ? `${hhmm}:${pad(d.getSeconds())}`
    : `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${hhmm}:${pad(d.getSeconds())}`;
}

function formatLatencyShort(ms) {
  if (ms == null || ms === "" || !Number.isFinite(Number(ms))) return "";
  const n = Number(ms);
  return n >= 1000 ? `${(n / 1000).toFixed(1)}s` : `${Math.round(n)}ms`;
}

function makeChatBadge(text, extraCls = "") {
  const span = document.createElement("span");
  span.className = extraCls ? `chat-mini-badge ${extraCls}` : "chat-mini-badge";
  span.textContent = text;
  return span;
}

function makeChatSenderBotBadge() {
  const badge = makeChatBadge("机器人", "bot-identity-badge chat-sender-bot-badge");
  badge.dataset.chatBotBadge = "1";
  badge.title = "外部机器人账号";
  return badge;
}

function syncChatStreamUserBotBadges(userId, isBotFlag) {
  const uid = String(userId || "").trim();
  if (!uid) return;
  const flag = Boolean(isBotFlag);
  for (const m of state.chatMessages) {
    if (m && m.role !== "assistant" && String(m.user_id || "").trim() === uid) {
      m.sender_is_bot = flag;
    }
  }
  if (!els.chatMessagesStream) return;
  const rows = els.chatMessagesStream.querySelectorAll(".chat-msg-row[data-chat-user-id]");
  for (const row of rows) {
    if (row.dataset.chatUserId !== uid) continue;
    const meta = row.querySelector(".chat-msg-meta");
    if (!meta) continue;
    const existing = meta.querySelector('[data-chat-bot-badge="1"]');
    if (flag) {
      if (!existing) {
        const senderEl = meta.querySelector(".chat-msg-sender");
        const badge = makeChatSenderBotBadge();
        if (senderEl && senderEl.nextSibling) {
          meta.insertBefore(badge, senderEl.nextSibling);
        } else {
          meta.appendChild(badge);
        }
      }
    } else if (existing) {
      existing.remove();
    }
  }
}

const _MEDIA_TAG_START_RE =
  /\[(图片|梗图|擦边\/色图|表情包|动画表情)(?:[:：]|\])/g;

function _normMediaCaption(text) {
  return String(text || "")
    .trim()
    .toLowerCase()
    .replace(/\s+/g, " ")
    .replace(/[。，、.!！?？;；:：\s]+$/g, "");
}

function _isTagCompatibleWithMedia(tag, item) {
  const kind = String(item?.kind || "").toLowerCase();
  const cat = String(item?.category || "").toLowerCase();
  const hasStickerId = item?.sticker_id != null && item?.sticker_id !== "";
  const isSticker = kind === "sticker" || cat === "sticker" || hasStickerId;
  if (tag === "表情包" || tag === "动画表情") return isSticker;
  if (tag === "擦边/色图") return kind === "nsfw" || cat === "nsfw" || !isSticker;
  if (tag === "梗图") return kind === "meme" || cat === "meme" || !isSticker;
  return !isSticker;
}

function _findQuoteBlockEnd(raw, startIdx) {
  let depth = 0;
  for (let i = startIdx; i < raw.length && raw[i] !== "\n"; i += 1) {
    if (raw[i] === "[") {
      depth += 1;
    } else if (raw[i] === "]") {
      depth -= 1;
      if (depth === 0) {
        return i + 1;
      }
    }
  }
  return -1;
}

const _GENERIC_MEDIA_CAPTIONS = new Set([
  "[动画表情]",
  "[表情包]",
  "[表情]",
  "[图片]",
]);

export function stripRedundantMediaText(content, media) {
  const raw = String(content ?? "");
  if (!Array.isArray(media) || media.length === 0) {
    return raw;
  }
  const pool = media
    .filter((item) => item && typeof item === "object")
    .map((item) => {
      const rawNorm = _normMediaCaption(item.caption);
      const captionNorm = _GENERIC_MEDIA_CAPTIONS.has(rawNorm) ? "" : rawNorm;
      return {
        item,
        captionNorm,
        used: false,
      };
    });
  if (pool.length === 0) {
    return raw;
  }

  // Scan candidate media tags while skipping outer `[回复 ...]` quote blocks by bracket depth.
  const tokens = [];
  let cursor = 0;
  while (cursor < raw.length) {
    if (raw.startsWith("[回复", cursor)) {
      const qEnd = _findQuoteBlockEnd(raw, cursor);
      if (qEnd > cursor) {
        cursor = qEnd;
        continue;
      }
    }
    _MEDIA_TAG_START_RE.lastIndex = cursor;
    const match = _MEDIA_TAG_START_RE.exec(raw);
    if (!match) break;

    const quoteIdx = raw.indexOf("[回复", cursor);
    if (quoteIdx >= 0 && quoteIdx < match.index) {
      const qEnd = _findQuoteBlockEnd(raw, quoteIdx);
      if (qEnd > quoteIdx) {
        cursor = qEnd;
        continue;
      }
    }

    const startIdx = match.index;
    const tag = match[1];
    let endIdx = -1;
    let body = "";
    if (match[0].endsWith("]")) {
      endIdx = startIdx + match[0].length;
    } else {
      let depth = 1;
      let firstCloseIdx = -1;
      const bodyStart = startIdx + match[0].length;
      for (let i = bodyStart; i < raw.length && raw[i] !== "\n"; i += 1) {
        const ch = raw[i];
        if (ch === "[") {
          depth += 1;
        } else if (ch === "]") {
          if (firstCloseIdx < 0) firstCloseIdx = i;
          depth -= 1;
          if (depth === 0) {
            endIdx = i + 1;
            break;
          }
        }
      }
      if (endIdx < 0 && firstCloseIdx >= 0) {
        endIdx = firstCloseIdx + 1;
      }
      if (endIdx < 0) {
        cursor = startIdx + 1;
        continue;
      }
      body = raw.slice(bodyStart, endIdx - 1);
    }

    tokens.push({
      startIdx,
      endIdx,
      tag,
      bodyNorm: _normMediaCaption(body),
      strip: false,
    });
    cursor = endIdx;
  }

  if (tokens.length === 0) {
    return raw;
  }

  let strippedAny = false;

  // Pass 1: match captioned tags first with type compatibility and safe caption matching.
  for (const tok of tokens) {
    if (!tok.bodyNorm) continue;
    let matchedIdx = pool.findIndex(
      (entry) =>
        !entry.used &&
        entry.captionNorm &&
        _isTagCompatibleWithMedia(tok.tag, entry.item) &&
        (entry.captionNorm === tok.bodyNorm ||
          (entry.captionNorm.length >= 4 &&
            tok.bodyNorm.startsWith(entry.captionNorm)))
    );
    if (matchedIdx < 0) {
      matchedIdx = pool.findIndex(
        (entry) =>
          !entry.used &&
          !entry.captionNorm &&
          _isTagCompatibleWithMedia(tok.tag, entry.item)
      );
    }
    if (matchedIdx >= 0) {
      pool[matchedIdx].used = true;
      tok.strip = true;
      strippedAny = true;
    }
  }

  // Pass 2: match standalone bare tags against remaining unconsumed bare media items
  // (and allow bare `[擦边/色图]` to match unconsumed `nsfw` items for placeholder mode).
  for (const tok of tokens) {
    if (tok.strip || tok.bodyNorm) continue;
    let matchedIdx = pool.findIndex(
      (entry) =>
        !entry.used &&
        !entry.captionNorm &&
        _isTagCompatibleWithMedia(tok.tag, entry.item)
    );
    if (matchedIdx < 0 && tok.tag === "擦边/色图") {
      matchedIdx = pool.findIndex((entry) => {
        if (entry.used) return false;
        const kind = String(entry.item?.kind || "").toLowerCase();
        const cat = String(entry.item?.category || "").toLowerCase();
        return kind === "nsfw" || cat === "nsfw";
      });
    }
    if (matchedIdx < 0) {
      matchedIdx = pool.findIndex((entry) => !entry.used && !entry.captionNorm);
    }
    if (matchedIdx >= 0) {
      pool[matchedIdx].used = true;
      tok.strip = true;
      strippedAny = true;
    }
  }

  if (!strippedAny) {
    return raw;
  }

  let out = "";
  let pos = 0;
  for (const tok of tokens) {
    if (!tok.strip) continue;
    out += raw.slice(pos, tok.startIdx);
    pos = tok.endIdx;
  }
  out += raw.slice(pos);

  return out
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n[ \t]+/g, "\n")
    .replace(/[ \t]{2,}/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function extractLeadingReplyQuote(text) {
  const s = String(text ?? "");
  if (!s.startsWith("[回复")) return { quote: "", rest: s };
  if (s.length > 3 && ![" ", "]", ":", "："].includes(s[3])) {
    return { quote: "", rest: s };
  }
  let depth = 0;
  let endIdx = -1;
  for (let i = 0; i < s.length; i += 1) {
    if (s[i] === "[") {
      depth += 1;
    } else if (s[i] === "]") {
      depth -= 1;
      if (depth === 0) {
        endIdx = i;
        break;
      }
    }
  }
  if (endIdx < 0) return { quote: "", rest: s };
  return {
    quote: s.slice(0, endIdx + 1),
    rest: s.slice(endIdx + 1).replace(/^\s+/, ""),
  };
}

function isLegacyRawQqMarkdown(text) {
  if (!text) return false;
  return (
    text.includes("[](%7B%22version%22") ||
    text.includes('[]({"version"') ||
    text.includes("mqqapi://") ||
    text.includes("qqbot.ugcimg.cn")
  );
}

function normalizeCardDedupText(text) {
  return String(text || "")
    .replace(/\[卡片图片(?:×\d+)?\]/g, " ")
    .replace(/\[[^\]\[\n]{1,16}\]/g, " ")
    .replace(/^[ \t]*#{1,6}(?:[ \t]+|$)/gm, "")
    .replace(/＠/g, "@")
    .replace(/\s+/g, " ")
    .trim();
}

function foldDuplicateLegacyTail(cleaned) {
  const text = String(cleaned || "").trim();
  if (!text) return text;
  const splitRe = /(?:\n+|\s+)(?=(?:[@＠]\S+\s+)?\S)/g;
  const positions = [];
  let m;
  while ((m = splitRe.exec(text)) !== null) {
    positions.push(m.index);
  }
  for (let i = positions.length - 1; i >= 0; i -= 1) {
    const pos = positions[i];
    const head = text.slice(0, pos).trim();
    const tail = text.slice(pos).trim();
    if (!head || !tail) continue;
    const headNorm = normalizeCardDedupText(head);
    const headNoLeadMention = normalizeCardDedupText(
      head.replace(/^[@＠]\S+\s*/, "")
    );
    const tailNorm = normalizeCardDedupText(tail);
    const tailNoLeadMention = normalizeCardDedupText(
      tail.replace(/^[@＠]\S+\s*/, "")
    );
    if (
      tailNorm &&
      (tailNorm === headNorm ||
        (headNoLeadMention && tailNorm === headNoLeadMention) ||
        (tailNoLeadMention &&
          (tailNoLeadMention === headNorm ||
            (headNoLeadMention && tailNoLeadMention === headNoLeadMention))))
    ) {
      return head;
    }
  }
  return text;
}

function formatLegacyQqMarkdown(rawText) {
  const IMG_SENTINEL = "\u0000QQMDIMG\u0000";
  let text = String(rawText ?? "").replace(/\r\n?/g, "\n");
  text = text.replace(/\[\]\(([^)\n]*)\)/g, (full, target) => {
    try {
      const decoded = decodeURIComponent(target).trim();
      if (decoded.startsWith("{") && decoded.endsWith("}")) return "";
    } catch {
      const trimmed = String(target || "").trim();
      if (trimmed.startsWith("{") && trimmed.endsWith("}")) return "";
    }
    return full;
  });
  text = text.replace(/!\[[^\]\n]*\]\([^)\n]+\)/g, IMG_SENTINEL);
  text = text.replace(
    /\[([^\]\n]*)\]\((mqqapi:\/\/[^)\n]+)\)/gi,
    (_full, rawLabel, rawUrl) => {
      const label = String(rawLabel || "").trim();
      const urlStr = String(rawUrl || "").trim();
      const qIdx = urlStr.indexOf("?");
      const base = (qIdx >= 0 ? urlStr.slice(0, qIdx) : urlStr).toLowerCase();
      const params = new URLSearchParams(qIdx >= 0 ? urlStr.slice(qIdx + 1) : "");
      if (base === "mqqapi://markdown/mention") {
        const atType = String(params.get("at_type") || "").trim().toLowerCase();
        const tinyid = String(params.get("at_tinyid") || "").trim();
        const uin = String(params.get("at_uin") || "").trim();
        const cleanName = label.replace(/^[@＠]+/, "").trim();
        if (
          atType === "all" ||
          tinyid.toLowerCase() === "all" ||
          uin.toLowerCase() === "all"
        ) {
          return "＠全体成员";
        }
        if (cleanName) return `＠${cleanName}`;
        const effId = tinyid && tinyid !== "0" ? tinyid : uin && uin !== "0" ? uin : "";
        return effId ? `＠${effId}` : "";
      }
      if (base === "mqqapi://aio/inlinecmd") {
        if (!label) return "";
        return label.startsWith("[") && label.endsWith("]") ? label : `[${label}]`;
      }
      return label;
    }
  );
  text = text.replace(/mqqapi:\/\/\S+/gi, "");
  text = text.replace(
    /\u0000QQMDIMG\u0000(?:[\s#]*\u0000QQMDIMG\u0000)*/g,
    (run) => {
      const count = run.split(IMG_SENTINEL).length - 1;
      return count > 1 ? `[卡片图片×${count}]` : "[卡片图片]";
    }
  );
  text = text
    .replace(/^[ \t]*#{1,6}(?:[ \t]+|$)/gm, "")
    .replace(/[ \t]+$/gm, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  text = foldDuplicateLegacyTail(text);
  if (text.length > 800) {
    text = `${text.slice(0, 800)}...`;
  }
  return text;
}

function renderBotCard(parentEl, cardBody) {
  const card = document.createElement("div");
  card.className = "chat-bot-card";

  const header = document.createElement("div");
  header.className = "chat-bot-card-header";
  const badge = document.createElement("span");
  badge.className = "chat-bot-card-badge";
  badge.textContent = "卡片消息";
  header.appendChild(badge);
  card.appendChild(header);

  const body = document.createElement("div");
  body.className = "chat-bot-card-body";
  const lines = String(cardBody || "").split(/\r?\n/);
  const tokenRe = /(\[卡片图片(?:×\d+)?\]|\[[^\]\[\n]{1,16}\])/g;
  const mediaTagRe =
    /^\[(?:表情包|梗图|图片|擦边\/色图|分享卡片|语音|视频|文件|表情|回复)(?:[:：]|\]$)/;

  for (const line of lines) {
    const lineEl = document.createElement("div");
    lineEl.className = "chat-bot-card-line";
    if (!line.trim()) {
      lineEl.classList.add("is-blank");
      body.appendChild(lineEl);
      continue;
    }
    const parts = line.split(tokenRe);
    for (let i = 0; i < parts.length; i += 1) {
      const part = parts[i];
      if (!part) continue;
      if (i % 2 === 1) {
        if (/^\[卡片图片(?:×\d+)?\]$/.test(part)) {
          const mediaChip = document.createElement("span");
          mediaChip.className = "chat-media-tag chat-card-media";
          mediaChip.textContent = part;
          lineEl.appendChild(mediaChip);
        } else if (mediaTagRe.test(part)) {
          const mediaChip = document.createElement("span");
          mediaChip.className = "chat-media-tag";
          mediaChip.textContent = part;
          lineEl.appendChild(mediaChip);
        } else {
          const cmdChip = document.createElement("span");
          cmdChip.className = "chat-card-cmd";
          cmdChip.setAttribute("aria-disabled", "true");
          cmdChip.textContent = part.slice(1, -1);
          lineEl.appendChild(cmdChip);
        }
      } else {
        lineEl.appendChild(document.createTextNode(part));
      }
    }
    body.appendChild(lineEl);
  }
  card.appendChild(body);
  parentEl.appendChild(card);
}

function renderBubbleContent(bubbleEl, rawText) {
  bubbleEl.textContent = "";
  const { quote, rest: afterQuote } = extractLeadingReplyQuote(rawText);
  if (quote) {
    const quoteDiv = document.createElement("div");
    quoteDiv.className = "chat-quote-strip";
    quoteDiv.textContent = quote;
    bubbleEl.appendChild(quoteDiv);
  }
  const rest = afterQuote;

  const cardPrefixMatch = rest.match(/^\[卡片消息\](?:\r?\n|[ \t]+)?([\s\S]*)$/);
  if (cardPrefixMatch && cardPrefixMatch[1].trim()) {
    renderBotCard(bubbleEl, cardPrefixMatch[1].trim());
    return;
  }
  if (isLegacyRawQqMarkdown(rest)) {
    const cleanedLegacy = formatLegacyQqMarkdown(rest);
    if (cleanedLegacy) {
      renderBotCard(bubbleEl, cleanedLegacy);
      return;
    }
  }

  const mediaRe =
    /(\[(?:表情包|梗图|图片|擦边\/色图|分享卡片|语音|视频|文件)(?::|：)[^\]]*\])/g;
  const parts = rest.split(mediaRe);
  for (let i = 0; i < parts.length; i += 1) {
    const part = parts[i];
    if (!part) continue;
    if (i % 2 === 1) {
      const chip = document.createElement("span");
      chip.className = "chat-media-tag";
      chip.textContent = part;
      bubbleEl.appendChild(chip);
    } else {
      bubbleEl.appendChild(document.createTextNode(part));
    }
  }
}

function getMediaKindLabel(item) {
  const kind = String(item?.kind || "").toLowerCase();
  const cat = String(item?.category || "").toLowerCase();
  if (kind === "nsfw" || cat === "nsfw") return "NSFW";
  if (kind === "sticker" || cat === "sticker") return "表情包";
  if (kind === "meme" || cat === "meme") return "梗图";
  return "图片";
}

function renderBubbleMedia(bubbleEl, mediaItems) {
  if (!Array.isArray(mediaItems) || mediaItems.length === 0) return;
  const list = document.createElement("div");
  list.className = "chat-media-list";
  for (const item of mediaItems) {
    if (!item || typeof item !== "object") continue;
    const stickerId = item.sticker_id;
    const sha256 = typeof item.sha256 === "string" ? item.sha256.trim() : "";
    let url = "";
    let mediaKey = "";
    if (stickerId != null && stickerId !== "") {
      url = withReplayRunIdUrl(
        buildStickerImageUrl(stickerId, { preview: true })
      );
      mediaKey = `sticker:${state.chatReplayRunId || ""}:p${STICKER_PREVIEW_VERSION}:${stickerId}`;
    } else if (sha256) {
      url = withReplayRunIdUrl(`/api/media/${encodeURIComponent(sha256)}`);
      mediaKey = `media:${state.chatReplayRunId || ""}:${sha256}`;
    }
    const label = getMediaKindLabel(item);
    const caption = String(item.caption || "").trim();
    const isNsfw =
      String(item.kind || "").toLowerCase() === "nsfw" ||
      String(item.category || "").toLowerCase() === "nsfw";

    const card = document.createElement("div");
    card.className = "chat-media-card";

    if (url && mediaKey) {
      const wrap = document.createElement("div");
      wrap.className = "chat-media-thumb-wrap";
      if (isNsfw) wrap.classList.add("is-nsfw");

      const img = document.createElement("img");
      img.className = "chat-media-thumb";
      img.loading = "lazy";
      img.alt = caption || label;

      const handleMissing = () => {
        wrap.textContent = "";
        wrap.classList.remove("is-nsfw", "is-revealed");
        const miss = document.createElement("div");
        miss.className = "chat-media-missing";
        miss.textContent = "图片缓存不可用";
        wrap.appendChild(miss);
      };

      bindMediaImgSrc(img, mediaKey, url, handleMissing);
      let maskBtn = null;
      const setRevealed = (revealed) => {
        wrap.classList.toggle("is-revealed", Boolean(revealed));
        if (maskBtn) {
          maskBtn.textContent = revealed ? "隐藏" : "NSFW · 点击查看";
        }
      };
      img.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (isNsfw && !wrap.classList.contains("is-revealed")) {
          setRevealed(true);
          return;
        }
        if (img.src) {
          openChatMediaLightbox(img.src, { caption, label });
        }
      });
      wrap.appendChild(img);

      if (isNsfw) {
        maskBtn = document.createElement("button");
        maskBtn.type = "button";
        maskBtn.className = "chat-media-nsfw-mask";
        maskBtn.textContent = "NSFW · 点击查看";
        maskBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          setRevealed(!wrap.classList.contains("is-revealed"));
        });
        wrap.appendChild(maskBtn);
      }
      card.appendChild(wrap);
    }

    const meta = document.createElement("div");
    meta.className = "chat-media-meta";
    meta.appendChild(makeChatBadge(label, isNsfw ? "is-muted" : "is-source"));
    if (caption) {
      const capEl = document.createElement("span");
      capEl.className = "chat-media-caption";
      capEl.textContent = caption;
      meta.appendChild(capEl);
    }
    card.appendChild(meta);
    list.appendChild(card);
  }
  if (list.childElementCount > 0) {
    bubbleEl.appendChild(list);
  }
}

function formatEpisodeClock(ts) {
  if (ts == null || ts === "") return "";
  const d = typeof ts === "number" ? new Date(ts * 1000) : new Date(String(ts));
  if (Number.isNaN(d.getTime())) return "";
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function formatEpisodeReason(reason, prob) {
  const map = {
    initial: "初始话题",
    hard_timeout: "超时切段",
    jev_new_episode: "语义切段",
    jev_degraded_new_episode: "降级切段",
    migrated: "历史活跃话题",
    sleep_wakeup: "睡醒切段",
  };
  const base = map[reason] || reason || "";
  if (typeof prob === "number" && Number.isFinite(prob)) {
    return base ? `${base} (连续性 ${prob.toFixed(2)})` : `连续性 ${prob.toFixed(2)}`;
  }
  return base;
}

function buildChatEpisodeGroups(filteredMsgs) {
  const backendEps = Array.isArray(state.chatEpisodes) ? state.chatEpisodes : [];
  if (backendEps.length > 0) {
    const groups = [];
    let current = null;
    for (const msg of filteredMsgs) {
      const matched =
        backendEps.find(
          (ep) => msg.id >= ep.start_msg_id && msg.id <= ep.end_msg_id
        ) || null;
      const key = matched ? `ep:${matched.episode_id}` : "ep:none";
      if (!current || current.key !== key) {
        current = { key, episode: matched, messages: [] };
        groups.push(current);
      }
      current.messages.push(msg);
    }
    return groups;
  }

  // Fallback for legacy pages without episodes table rows: derive from traces.
  const groups = [];
  let current = null;
  let activeEpId = null;
  for (const msg of filteredMsgs) {
    const tids = state.chatTracesByMsgId.get(String(msg.id)) || [];
    const linked = tids.map((id) => state.chatTracesById.get(id)).filter(Boolean);
    const newEpTrace = linked.find((tr) => tr.new_episode === true) || null;
    const epTrace = newEpTrace || linked.find((tr) => tr.episode_id != null) || null;
    const epId = epTrace?.episode_id ?? activeEpId;
    const shouldSplit =
      newEpTrace != null || (epId != null && activeEpId != null && epId !== activeEpId);
    if (!current || shouldSplit) {
      activeEpId = epId;
      current = {
        key: epId != null ? `trace-ep:${epId}:${groups.length}` : `trace-ep:none:${groups.length}`,
        episode:
          epId != null
            ? {
                episode_id: epId,
                started_at: msg.created_at,
                ended_at: msg.created_at,
                open_reason: epTrace?.continuity_reason || "",
                continuity_probability: epTrace?.continuity_probability ?? null,
                is_active: false,
              }
            : null,
        messages: [],
      };
      groups.push(current);
    }
    current.messages.push(msg);
    if (current.episode) {
      current.episode.ended_at = msg.created_at;
    }
  }
  if (groups.length > 0 && groups[groups.length - 1].episode) {
    groups[groups.length - 1].episode.is_active = true;
  }
  return groups;
}

function getTracePillMeta(tr) {
  const lat = formatLatencyShort(tr.total_latency_ms ?? tr.decision_latency_ms);
  const prob =
    typeof tr.jev_reply_probability === "number"
      ? `Jev ${tr.jev_reply_probability.toFixed(2)}`
      : "";
  const skipReason = String(tr.skip_reason || "").trim();
  const reason = String(tr.reason || "").trim();
  if (tr.error) {
    const parts = ["异常", reason || "error"];
    if (lat) parts.push(lat);
    return { label: parts.join(" · "), cls: "is-error" };
  }
  if (skipReason === "filtered_sleep" || reason === "filtered_sleep") {
    return { label: "睡眠静默", cls: "is-sleep" };
  }
  if (reason === "bedtime_goodnight") {
    const parts = ["睡前自然道晚安"];
    if (tr.dry_run) parts.push("DRY-RUN");
    if (lat) parts.push(lat);
    return {
      label: parts.join(" · "),
      cls: tr.dry_run ? "is-dryrun" : "is-replied",
    };
  }
  if (skipReason === "cancelled_recalled" || reason === "cancelled_recalled") {
    const parts = ["目标已撤回"];
    if (lat) parts.push(lat);
    return { label: parts.join(" · "), cls: "is-stale" };
  }
  if (skipReason === "cancelled_stale" || reason === "cancelled_stale") {
    const parts = ["过时取消"];
    if (lat) parts.push(lat);
    return { label: parts.join(" · "), cls: "is-stale" };
  }
  if (skipReason === "cancelled_low_value" || reason === "cancelled_low_value") {
    const parts = ["发前质检拦截（空话/低价值）"];
    if (lat) parts.push(lat);
    return { label: parts.join(" · "), cls: "is-stale" };
  }
  if (skipReason === "cancelled_critic" || reason === "cancelled_critic") {
    const parts = ["品控闸拦截"];
    if (lat) parts.push(lat);
    return { label: parts.join(" · "), cls: "is-stale" };
  }
  if (
    skipReason === "cancelled_group_muted" ||
    reason === "cancelled_group_muted"
  ) {
    const parts = ["禁言中止"];
    if (lat) parts.push(lat);
    return { label: parts.join(" · "), cls: "is-muted-cancelled" };
  }
  if (skipReason === "speaker_no_reply" || reason === "speaker_no_reply") {
    const parts = ["发言阶段主动弃权 [NO_REPLY]"];
    if (lat) parts.push(lat);
    return { label: parts.join(" · "), cls: "is-filtered" };
  }
  if (tr.dry_run) {
    const parts = ["DRY-RUN"];
    if (prob) parts.push(prob);
    if (lat) parts.push(lat);
    return { label: parts.join(" · "), cls: "is-dryrun" };
  }
  if (tr.reply_sent || tr.should_reply) {
    const parts = ["已回复"];
    if (prob) parts.push(prob);
    if (lat) parts.push(lat);
    return { label: parts.join(" · "), cls: "is-replied" };
  }
  const reasonMap = {
    director_mentioned: "直接唤醒/场控回复",
    director_degraded: "场控降级忽略",
    director_wait: "场控等待",
    director_ignore: "场控忽略",
    speaker_no_reply: "发言阶段主动弃权 [NO_REPLY]",
    filtered_group_muted: "群禁言跳过",
    filtered_unanswered_backoff: "连续无人理退避中",
    filtered_proactive_cooldown: "主动起话头冷却中",
    filtered_recent_share: "近期话语份额已满",
    cancelled_stale_deterministic: "发送前确定性过时取消",
    cancelled_recalled: "发送前目标消息已撤回取消",
    cancelled_critic: "品控闸拦截",
    cancelled_group_muted: "禁言中止",
    filtered_group_silent: "该群已设静默仅回@",
    filtered_at_other: "句首@他人拦截",
    filtered_at_other_followup: "跟进 @他人 对话拦截",
    filtered_pair_private: "群友双人私聊拦截",
    filtered_bot_loop: "外部机器人防乒乓死循环拦截",
    filtered_external_bot_cooldown: "外部机器人冷插话冷却中",
    filtered_external_bot_target: "目标为外部机器人拦截",
    filtered_external_bot_replied: "外部机器人已回复该消息拦截",
    filtered_dropped_target: "同目标近期已弃权/拦截跳过",
    filtered_drop_backoff: "主动插话连续弃权/拦截退避中",
    skipped_low_signal: "低信号直跳",
  };
  const labelReason = reasonMap[skipReason] || reasonMap[reason] || reason || "skip";
  const parts = ["已过滤", labelReason];
  if (prob) parts.push(prob);
  return { label: parts.join(" · "), cls: "is-filtered" };
}

function syncChatTypeTabsDom() {
  for (const [key, btn] of [
    ["all", els.chatTypeAll],
    ["group", els.chatTypeGroup],
    ["private", els.chatTypePrivate],
  ]) {
    if (!btn) continue;
    const active = state.chatTypeFilter === key;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
}

function renderChatSessionList() {
  if (!els.chatSessionList) return;
  els.chatSessionList.textContent = "";
  const sessions = state.chatSessions;

  if (els.chatMobileSessionSelect) {
    els.chatMobileSessionSelect.textContent = "";
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = sessions.length
      ? "切换群聊或私聊..."
      : "暂无会话记录";
    els.chatMobileSessionSelect.appendChild(placeholder);
    for (const s of sessions) {
      const opt = document.createElement("option");
      opt.value = s.session_key;
      const prefix = s.chat_type === "group" ? "[群]" : "[私]";
      opt.textContent = `${prefix} ${s.display_name || s.session_key} (${s.message_count ?? 0})`;
      els.chatMobileSessionSelect.appendChild(opt);
    }
    els.chatMobileSessionSelect.value = state.chatActiveSessionKey || "";
  }

  if (!sessions.length) {
    const empty = document.createElement("div");
    empty.className = "loading-state";
    empty.textContent = "暂无匹配的群聊或私聊会话记录。";
    els.chatSessionList.appendChild(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const sess of sessions) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chat-session-item";
    if (sess.session_key === state.chatActiveSessionKey) {
      btn.classList.add("active");
    }
    btn.addEventListener("click", () => selectChatSession(sess.session_key));

    const img = document.createElement("img");
    img.className = "chat-avatar";
    img.alt = sess.display_name || sess.session_key;
    const isGrp = sess.chat_type === "group";
    bindAvatarImgSrc(
      img,
      isGrp ? "group" : "user",
      isGrp ? sess.group_id : sess.user_id
    );

    const body = document.createElement("div");
    body.className = "chat-session-body";

    const top = document.createElement("div");
    top.className = "chat-session-top";
    const nameEl = document.createElement("span");
    nameEl.className = "chat-session-name";
    nameEl.textContent = sess.display_name || sess.session_key;
    const timeEl = document.createElement("span");
    timeEl.className = "chat-session-time";
    timeEl.textContent = formatChatTime(sess.last_created_at, true);
    top.append(nameEl, timeEl);

    const sub = document.createElement("div");
    sub.className = "chat-session-sub";
    sub.appendChild(
      makeChatBadge(isGrp ? "群聊" : "私聊", isGrp ? "is-group" : "is-private")
    );
    const idSpan = document.createElement("span");
    idSpan.className = "mono";
    idSpan.textContent = `${isGrp ? sess.group_id || "" : sess.user_id || ""} · ${
      sess.message_count ?? 0
    }条`;
    sub.appendChild(idSpan);
    if (sess.is_muted) sub.appendChild(makeChatBadge("已禁言", "is-muted"));
    if (!state.chatReplayRunId) {
      if (sess.disabled || sess.mode === "disabled") {
        sub.appendChild(makeChatBadge("已停用", "is-disabled"));
      } else if (state.dryRun && !sess.is_dry_run) {
        sub.appendChild(makeChatBadge("实盘", "is-live"));
      } else if (sess.is_dry_run) {
        sub.appendChild(makeChatBadge("静默", "is-dryrun"));
      }
    }

    const preview = document.createElement("div");
    preview.className = "chat-session-preview";
    const senderPrefix = sess.last_sender_name ? `${sess.last_sender_name}: ` : "";
    preview.textContent = `${senderPrefix}${sess.last_content || ""}`;

    body.append(top, sub, preview);
    btn.append(img, body);
    frag.appendChild(btn);
  }
  els.chatSessionList.appendChild(frag);
}

function formatMuteSourceLabel(source) {
  const s = String(source || "").trim();
  if (s === "event") return "事件推送";
  if (s === "api_sync") return "接口反查";
  if (s === "fallback") return "发送失败兜底";
  return s || "未知来源";
}

function formatMuteRemainingText(mute, nowSec = Date.now() / 1000) {
  if (!mute) return "";
  if (mute.kind === "whole") {
    return "全员禁言中（等待群主/管理员解除）";
  }
  let remSec = null;
  if (typeof mute.muted_until === "number" && Number.isFinite(mute.muted_until)) {
    remSec = Math.max(0, Math.floor(mute.muted_until - nowSec));
  } else if (
    typeof mute.remaining_sec === "number" &&
    Number.isFinite(mute.remaining_sec)
  ) {
    remSec = Math.max(0, Math.floor(mute.remaining_sec));
  }
  if (remSec === null) return "时长未知";
  if (remSec <= 0) return "即将到期";
  const hrs = Math.floor(remSec / 3600);
  const mins = Math.floor((remSec % 3600) / 60);
  const secs = remSec % 60;
  if (hrs > 0) return `剩余 ${hrs}小时${mins}分`;
  if (mins > 0) return `剩余 ${mins}分${secs}秒`;
  return `剩余 ${secs}秒`;
}

async function handleChatMuteAction(gid, action, triggerBtn) {
  const cleanGid = String(gid || "").trim();
  if (!cleanGid || state.chatReplayRunId) return;
  if (triggerBtn) triggerBtn.disabled = true;
  try {
    const url =
      action === "recheck"
        ? `/api/groups/${encodeURIComponent(cleanGid)}/mute/recheck`
        : `/api/groups/${encodeURIComponent(cleanGid)}/mute`;
    const method = action === "recheck" ? "POST" : "DELETE";
    const res = await apiFetch(url, { method });
    if (res.status === 401) {
      openAuthModal("访问令牌无效，请重新输入。");
      return;
    }
    if (!res.ok) {
      showToast(
        res.data?.detail ||
          `${action === "recheck" ? "重新检测" : "强制解除"}失败 (${res.status})`,
        "danger"
      );
      return;
    }
    const nextMuted = Boolean(res.data?.is_muted);
    const nextMute = res.data?.mute ?? null;
    if (Array.isArray(state.chatSessions)) {
      for (const s of state.chatSessions) {
        if (String(s.group_id || "").trim() === cleanGid) {
          s.is_muted = nextMuted;
          s.mute = nextMute;
        }
      }
      state.chatSessionsSignature = buildChatSessionsSignature(state.chatSessions);
    }
    if (
      state.chatActiveSession &&
      String(state.chatActiveSession.group_id || "").trim() === cleanGid
    ) {
      state.chatActiveSession.is_muted = nextMuted;
      state.chatActiveSession.mute = nextMute;
    }
    renderChatSessionList();
    renderActiveChatHeader();
    if (action === "recheck") {
      showToast(
        nextMuted
          ? `已重新检测群 ${cleanGid}：当前仍处于禁言状态`
          : `已重新检测群 ${cleanGid}：禁言已解除`,
        nextMuted ? "warning" : "success"
      );
    } else {
      showToast(`已强制解除群 ${cleanGid} 本地禁言状态`, "success");
    }
    void refreshChatSessionsSilent();
  } catch (err) {
    showToast(
      `操作失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    if (triggerBtn) triggerBtn.disabled = false;
  }
}

function renderActiveChatMuteBanner() {
  const banner = els.chatMuteBanner;
  if (!banner) return;
  banner.textContent = "";
  const sess = state.chatActiveSession;
  const isGrp = sess && sess.chat_type === "group";
  const mute = isGrp ? sess.mute : null;
  if (!isGrp || !mute) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");

  const info = document.createElement("div");
  info.className = "chat-mute-banner-info";
  const kindLabel = mute.kind === "whole" ? "全员禁言" : "单人禁言";
  info.appendChild(makeChatBadge(kindLabel, "is-muted"));

  const metaParts = [formatMuteRemainingText(mute)];
  if (mute.operator_name) {
    metaParts.push(`操作者：${mute.operator_name}`);
  }
  const metaEl = document.createElement("span");
  metaEl.className = "chat-mute-banner-meta";
  metaEl.textContent = metaParts.filter(Boolean).join(" · ");
  info.appendChild(metaEl);

  info.appendChild(
    makeChatBadge(formatMuteSourceLabel(mute.source), "is-source")
  );
  banner.appendChild(info);

  if (!state.chatReplayRunId && sess.group_id) {
    const actions = document.createElement("div");
    actions.className = "chat-mute-banner-actions";

    const recheckBtn = document.createElement("button");
    recheckBtn.type = "button";
    recheckBtn.className = "btn btn-secondary btn-sm";
    recheckBtn.textContent = "重新检测";
    recheckBtn.title = "主动调用 NapCat 接口双向同步本群禁言状态";
    recheckBtn.addEventListener("click", () => {
      void handleChatMuteAction(sess.group_id, "recheck", recheckBtn);
    });

    const forceBtn = document.createElement("button");
    forceBtn.type = "button";
    forceBtn.className = "btn btn-danger btn-sm";
    forceBtn.textContent = "强制解除";
    forceBtn.title = "强制清除本地内存与数据库中的禁言记录";
    forceBtn.addEventListener("click", () => {
      void handleChatMuteAction(sess.group_id, "force_clear", forceBtn);
    });

    actions.append(recheckBtn, forceBtn);
    banner.appendChild(actions);
  }
}

function renderActiveChatHeader() {
  const sess = state.chatActiveSession;
  if (!els.chatActiveTitle) return;
  if (!sess) {
    if (els.chatActiveAvatar) {
      els.chatActiveAvatar.classList.add("hidden");
      els.chatActiveAvatar.classList.remove("is-profile-clickable");
      els.chatActiveAvatar.removeAttribute("title");
    }
    if (els.btnChatProfile) {
      els.btnChatProfile.classList.add("hidden");
    }
    els.chatActiveTitle.textContent = "请选择左侧会话";
    if (els.chatActiveKey) els.chatActiveKey.textContent = "";
    if (els.chatActiveBadges) els.chatActiveBadges.textContent = "";
    renderActiveChatMuteBanner();
    renderGroupDryRunToggle();
    syncChatModelPresetSelect();
    return;
  }
  const isGrp = sess.chat_type === "group";
  if (els.chatActiveAvatar) {
    els.chatActiveAvatar.classList.remove("hidden");
    els.chatActiveAvatar.classList.add("is-profile-clickable");
    els.chatActiveAvatar.alt = sess.display_name || sess.session_key;
    els.chatActiveAvatar.title = isGrp ? "点击查看本群画像" : "点击查看私聊深度画像";
    bindAvatarImgSrc(
      els.chatActiveAvatar,
      isGrp ? "group" : "user",
      isGrp ? sess.group_id : sess.user_id
    );
  }
  if (els.btnChatProfile) {
    els.btnChatProfile.classList.remove("hidden");
    els.btnChatProfile.textContent = isGrp ? "群画像" : "私聊画像";
    els.btnChatProfile.title = isGrp
      ? "在右侧抽屉查看本群画像与成员统计"
      : "在右侧抽屉查看私聊深度画像与好感度";
  }
  els.chatActiveTitle.textContent = sess.display_name || sess.session_key;
  if (els.chatActiveKey) els.chatActiveKey.textContent = sess.session_key;
  if (els.chatActiveBadges) {
    els.chatActiveBadges.textContent = "";
    els.chatActiveBadges.appendChild(
      makeChatBadge(isGrp ? "群聊" : "私聊", isGrp ? "is-group" : "is-private")
    );
    if (sess.is_muted) {
      els.chatActiveBadges.appendChild(makeChatBadge("已禁言", "is-muted"));
    }
    if (!state.chatReplayRunId) {
      if (sess.disabled || sess.mode === "disabled") {
        els.chatActiveBadges.appendChild(makeChatBadge("已停用", "is-disabled"));
      } else if (state.dryRun && !sess.is_dry_run) {
        els.chatActiveBadges.appendChild(makeChatBadge("实盘", "is-live"));
      } else if (sess.is_dry_run) {
        els.chatActiveBadges.appendChild(makeChatBadge("静默", "is-dryrun"));
      }
    }
  }
  renderActiveChatMuteBanner();
  renderGroupDryRunToggle();
  syncChatModelPresetSelect();
}

const CHAT_AUTO_REFRESH_STORAGE_KEY = "spectra.chatAutoRefresh";
const CHAT_POLL_INTERVAL_MS = 3000;

function loadChatAutoRefreshPref() {
  try {
    const raw = window.localStorage.getItem(CHAT_AUTO_REFRESH_STORAGE_KEY);
    if (raw === "false" || raw === "0") return false;
    if (raw === "true" || raw === "1") return true;
  } catch {
    // ignore storage access errors
  }
  return true;
}

function saveChatAutoRefreshPref(enabled) {
  try {
    window.localStorage.setItem(
      CHAT_AUTO_REFRESH_STORAGE_KEY,
      enabled ? "true" : "false"
    );
  } catch {
    // ignore storage access errors
  }
}

function syncChatAutoRefreshButton() {
  const btn = els.chatAutoRefreshToggle;
  if (!btn) return;
  const active = Boolean(state.chatAutoRefresh);
  btn.classList.toggle("is-active", active);
  btn.setAttribute("aria-pressed", String(active));
  const label = btn.querySelector(".auto-refresh-label");
  if (label) {
    label.textContent = active ? "自动刷新：开" : "自动刷新：关";
  } else {
    btn.textContent = active ? "自动刷新：开" : "自动刷新：关";
  }
}

function buildChatSessionsSignature(sessions) {
  return (Array.isArray(sessions) ? sessions : [])
    .map((s) =>
      [
        s.session_key || "",
        s.last_message_id ?? "",
        s.message_count ?? "",
        s.display_name || "",
        s.last_sender_name || "",
        s.last_content || "",
        s.is_muted ? "1" : "0",
        s.mute?.kind || "",
        s.mute?.source || "",
        s.mute?.muted_until ?? "",
        s.is_dry_run ? "1" : "0",
        s.disabled ? "1" : "0",
        s.mode || "",
        state.dryRun ? "1" : "0",
      ].join("|")
    )
    .join("\n");
}

function updateChatNewMsgPill() {
  const pill = els.chatNewMsgPill;
  if (!pill) return;
  if (state.chatUnreadNewCount > 0) {
    pill.textContent = `↓ 有 ${state.chatUnreadNewCount} 条新消息`;
    pill.classList.remove("hidden");
  } else {
    pill.classList.add("hidden");
  }
}

function clearChatUnreadNewPill() {
  state.chatUnreadNewCount = 0;
  updateChatNewMsgPill();
}

function scrollChatStreamToBottom(smooth = true) {
  const scrollEl = els.chatStreamScroll;
  if (!scrollEl) return;
  if (smooth && typeof scrollEl.scrollTo === "function") {
    scrollEl.scrollTo({ top: scrollEl.scrollHeight, behavior: "smooth" });
  } else {
    scrollEl.scrollTop = scrollEl.scrollHeight;
  }
}

function canScheduleChatPoll() {
  const authModalOpen = Boolean(
    els.authModal && !els.authModal.classList.contains("hidden")
  );
  return (
    !authModalOpen &&
    !state.chatReplayRunId &&
    state.activePage === "chats" &&
    state.chatAutoRefresh === true &&
    document.visibilityState === "visible"
  );
}

function stopChatPolling() {
  if (state.chatPollTimer !== null) {
    window.clearTimeout(state.chatPollTimer);
    state.chatPollTimer = null;
  }
}

function scheduleNextChatPoll() {
  stopChatPolling();
  if (!canScheduleChatPoll()) return;
  state.chatPollTimer = window.setTimeout(() => {
    state.chatPollTimer = null;
    void pollChatIncremental();
  }, CHAT_POLL_INTERVAL_MS);
}

function startChatPolling({ immediate = false } = {}) {
  stopChatPolling();
  if (!canScheduleChatPoll()) return;
  if (immediate) {
    void pollChatIncremental();
  } else {
    scheduleNextChatPoll();
  }
}

async function refreshChatSessionsSilent() {
  if (state.chatReplayRunId || state.activePage !== "chats") {
    return { unauthorized: false };
  }
  const sessionsReqSeq = state.chatSessionsReqSeq;
  const typeSnapshot = state.chatTypeFilter || "all";
  const querySnapshot = state.chatSessionQuery;
  const params = new URLSearchParams();
  params.set("chat_type", typeSnapshot);
  if (querySnapshot) params.set("q", querySnapshot);
  params.set("limit", "100");
  try {
    const res = await apiFetch(`/api/chats?${params.toString()}`);
    if (res.status === 401) {
      return { unauthorized: true };
    }
    if (
      !res.ok ||
      state.chatReplayRunId ||
      state.activePage !== "chats" ||
      sessionsReqSeq !== state.chatSessionsReqSeq ||
      querySnapshot !== state.chatSessionQuery ||
      typeSnapshot !== (state.chatTypeFilter || "all")
    ) {
      return { unauthorized: false };
    }
    const nextSessions = Array.isArray(res.data?.sessions)
      ? res.data.sessions
      : [];
    const nextSig = buildChatSessionsSignature(nextSessions);
    if (nextSig === state.chatSessionsSignature) {
      return { unauthorized: false };
    }
    const prevScrollTop = els.chatSessionList ? els.chatSessionList.scrollTop : 0;
    state.chatSessions = nextSessions;
    state.chatSessionsSignature = nextSig;
    if (state.chatActiveSessionKey) {
      const updatedActive = nextSessions.find(
        (s) => s.session_key === state.chatActiveSessionKey
      );
      if (updatedActive) {
        state.chatActiveSession = updatedActive;
      }
    }
    renderChatSessionList();
    renderActiveChatHeader();
    if (els.chatSessionList) {
      els.chatSessionList.scrollTop = prevScrollTop;
    }
  } catch {
    // silent background poll: ignore transient network errors
  }
  return { unauthorized: false };
}

function getTopicColorIndex(topicId) {
  const n = Math.abs(Number(topicId) || 0);
  return n % 8;
}

function getSortedChatTopics() {
  return Array.from(state.chatTopicsMap.values()).sort((a, b) => {
    const aAct = a.status === "active" ? 0 : 1;
    const bAct = b.status === "active" ? 0 : 1;
    if (aAct !== bAct) return aAct - bAct;
    const diff = (Number(b.last_active_at) || 0) - (Number(a.last_active_at) || 0);
    if (diff !== 0) return diff;
    return (Number(b.id) || 0) - (Number(a.id) || 0);
  });
}

function buildChatTopicsSignature(topicsMap) {
  const list = Array.from(topicsMap.values()).sort(
    (a, b) => (Number(a.id) || 0) - (Number(b.id) || 0)
  );
  return JSON.stringify(
    list.map((t) => [
      t.id,
      t.title,
      t.summary,
      t.status,
      t.msg_count,
      t.bot_reply_count,
      t.end_reason,
      t.last_active_at,
    ])
  );
}

function mergeChatTopics(incomingTopics, { reset = false } = {}) {
  const nextMap = reset ? new Map() : new Map(state.chatTopicsMap);
  if (Array.isArray(incomingTopics)) {
    for (const t of incomingTopics) {
      if (t && typeof t.id === "number") {
        nextMap.set(t.id, t);
      }
    }
  }
  const nextSig = buildChatTopicsSignature(nextMap);
  const changed = reset || nextSig !== state.chatTopicsSignature;
  state.chatTopicsMap = nextMap;
  state.chatTopicsSignature = nextSig;
  if (
    state.chatTopicFilter != null &&
    !state.chatTopicsMap.has(state.chatTopicFilter)
  ) {
    state.chatTopicFilter = null;
  }
  return changed;
}

function formatTopicTooltip(topic, topicId, { clickable = false } = {}) {
  if (!topic) {
    return clickable
      ? `话题 #${topicId}\n点击按此话题筛选`
      : `话题 #${topicId}`;
  }
  const statusLabel = topic.status === "active" ? "活跃" : "已归档";
  const count = Number(topic.msg_count) || 0;
  const lines = [`#${topic.id} ${topic.title}（${statusLabel} · ${count} 条消息）`];
  if (topic.summary) lines.push(topic.summary);
  if (topic.end_reason) lines.push(`归档原因：${topic.end_reason}`);
  if (clickable) lines.push("点击按此话题筛选（再点一次取消）");
  return lines.join("\n");
}

function toggleChatTopicFilter(topicId) {
  const next = state.chatTopicFilter === topicId ? null : topicId;
  state.chatTopicFilter = next;
  renderChatTopicBar();
  renderChatStream();
}

function renderChatTopicBar() {
  const bar = els.chatTopicBar;
  if (!bar) return;
  const isGroup = String(state.chatActiveSessionKey || "").startsWith("group:");
  const topics = isGroup ? getSortedChatTopics() : [];
  if (!isGroup || topics.length === 0) {
    bar.textContent = "";
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  bar.textContent = "";
  const frag = document.createDocumentFragment();

  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.className = "chat-topic-pill is-all";
  if (state.chatTopicFilter == null) allBtn.classList.add("is-selected");
  allBtn.textContent = "全部话题";
  allBtn.title = "显示全群所有消息";
  allBtn.addEventListener("click", () => {
    if (state.chatTopicFilter != null) {
      state.chatTopicFilter = null;
      renderChatTopicBar();
      renderChatStream();
    }
  });
  frag.appendChild(allBtn);

  for (const t of topics) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `chat-topic-pill topic-color-${getTopicColorIndex(t.id)}`;
    if (t.status !== "active") btn.classList.add("is-archived");
    if (state.chatTopicFilter === t.id) btn.classList.add("is-selected");
    if (t.status === "active") {
      const dot = document.createElement("span");
      dot.className = "chat-topic-dot";
      dot.setAttribute("aria-hidden", "true");
      btn.appendChild(dot);
    }
    const label = document.createElement("span");
    label.textContent = `#${t.id} ${t.title || "未命名话题"}`;
    btn.appendChild(label);
    btn.title = formatTopicTooltip(t, t.id, { clickable: true });
    btn.addEventListener("click", () => toggleChatTopicFilter(t.id));
    frag.appendChild(btn);
  }
  bar.appendChild(frag);
}

async function pollChatIncremental() {
  if (state.chatPollInFlight) return;
  if (!canScheduleChatPoll()) {
    stopChatPolling();
    return;
  }
  state.chatPollInFlight = true;
  stopChatPolling();
  let hitUnauthorized = false;

  try {
    const sessionSnapshot = state.chatActiveSessionKey;
    const reqSeqSnapshot = state.chatMsgsReqSeq;
    const querySnapshot = state.chatMsgQuery;

    if (sessionSnapshot && !state.chatMsgsLoading) {
      const hasExisting = state.chatMessages.length > 0;
      const params = new URLSearchParams();
      if (hasExisting) {
        const maxId = state.chatMessages.reduce(
          (acc, m) => Math.max(acc, Number(m.id) || 0),
          0
        );
        const oldestId = state.chatOldestId ?? state.chatMessages[0].id;
        params.set("after_id", String(maxId));
        if (oldestId != null) {
          params.set("since_msg_id", String(oldestId));
        }
        params.set("limit", "100");
      } else {
        params.set("limit", "50");
      }
      if (querySnapshot) params.set("q", querySnapshot);

      const res = await apiFetch(
        `/api/chats/${encodeURIComponent(sessionSnapshot)}/messages?${params.toString()}`
      );
      if (res.status === 401) {
        hitUnauthorized = true;
        stopAllPolling();
        openAuthModal("访问令牌无效或已过期，请重新验证。");
        return;
      }
      if (
        res.ok &&
        res.data &&
        sessionSnapshot === state.chatActiveSessionKey &&
        reqSeqSnapshot === state.chatMsgsReqSeq &&
        querySnapshot === state.chatMsgQuery
      ) {
        const data = res.data;
        const incomingMsgs = Array.isArray(data.messages) ? data.messages : [];
        const incomingTraces = Array.isArray(data.traces) ? data.traces : [];
        const incomingEpisodes = Array.isArray(data.episodes)
          ? data.episodes
          : [];
        const incomingTopics = Array.isArray(data.topics) ? data.topics : [];
        const incomingTopicByMsg =
          data.topic_by_msg_id && typeof data.topic_by_msg_id === "object"
            ? data.topic_by_msg_id
            : null;
        const incomingMap = data.traces_by_msg_id || {};
        const incomingBadgesByTrace =
          data.call_badges_by_trace_id &&
          typeof data.call_badges_by_trace_id === "object"
            ? data.call_badges_by_trace_id
            : null;

        if (data.bot_name) state.chatBotName = data.bot_name;
        if (data.bot_self_id !== undefined) {
          state.chatBotSelfId = data.bot_self_id || null;
        }
        if (!hasExisting) {
          state.chatHasMore = Boolean(data.has_more);
        }

        const prevVisibleIds = new Set(
          getFilteredChatMessages().map((m) => m.id)
        );
        const existingIds = new Set(state.chatMessages.map((m) => m.id));
        const newMsgs = incomingMsgs.filter((m) => !existingIds.has(m.id));
        const newMsgIds = new Set(newMsgs.map((m) => m.id));
        const addedCount = newMsgs.length;
        if (addedCount > 0) {
          state.chatMessages = [...state.chatMessages, ...newMsgs];
          if (state.chatOldestId == null && state.chatMessages.length > 0) {
            state.chatOldestId = state.chatMessages[0].id;
          }
        }

        let tracesChanged = false;
        for (const tr of incomingTraces) {
          if (!tr || !tr.trace_id) continue;
          const prev = state.chatTracesById.get(tr.trace_id);
          if (!prev || JSON.stringify(prev) !== JSON.stringify(tr)) {
            state.chatTracesById.set(tr.trace_id, tr);
            tracesChanged = true;
          }
        }
        for (const [mid, tids] of Object.entries(incomingMap)) {
          const prev = state.chatTracesByMsgId.get(mid) || [];
          const nextList = Array.isArray(tids) ? tids : [];
          const merged = Array.from(new Set([...prev, ...nextList]));
          if (merged.length !== prev.length) {
            state.chatTracesByMsgId.set(mid, merged);
            tracesChanged = true;
          }
        }

        let badgesChanged = false;
        if (incomingBadgesByTrace) {
          for (const [tid, list] of Object.entries(incomingBadgesByTrace)) {
            if (!tid || !Array.isArray(list)) continue;
            const prev = state.chatCallBadgesByTraceId.get(tid);
            if (!prev || JSON.stringify(prev) !== JSON.stringify(list)) {
              state.chatCallBadgesByTraceId.set(tid, list);
              badgesChanged = true;
            }
          }
        }
        if (badgesChanged || tracesChanged || addedCount > 0) {
          for (const m of state.chatMessages) {
            if (syncMsgCallBadgesFromMap(m)) {
              badgesChanged = true;
            }
          }
        }

        let episodesChanged = false;
        const isGroupSession = String(sessionSnapshot || "").startsWith("group:");
        if (isGroupSession) {
          if (state.chatEpisodes.length > 0) {
            state.chatEpisodes = [];
            episodesChanged = true;
          }
        } else if (incomingEpisodes.length > 0 || state.chatEpisodes.length > 0) {
          const epById = new Map();
          for (const ep of state.chatEpisodes) {
            if (ep && ep.episode_id != null) epById.set(ep.episode_id, ep);
          }
          for (const ep of incomingEpisodes) {
            if (ep && ep.episode_id != null) epById.set(ep.episode_id, ep);
          }
          const nextEpisodes = Array.from(epById.values()).sort(
            (a, b) => (a.start_msg_id ?? 0) - (b.start_msg_id ?? 0)
          );
          if (
            JSON.stringify(state.chatEpisodes) !== JSON.stringify(nextEpisodes)
          ) {
            state.chatEpisodes = nextEpisodes;
            episodesChanged = true;
          }
        }

        let msgTopicsChanged = false;
        if (incomingTopicByMsg) {
          for (const m of state.chatMessages) {
            const key = String(m.id);
            if (Object.prototype.hasOwnProperty.call(incomingTopicByMsg, key)) {
              const nextTid = incomingTopicByMsg[key];
              if (typeof nextTid === "number" && m.topic_id !== nextTid) {
                m.topic_id = nextTid;
                msgTopicsChanged = true;
              }
            }
          }
        }

        const topicsChanged =
          incomingTopics.length > 0
            ? mergeChatTopics(incomingTopics, { reset: false })
            : false;
        if (topicsChanged) {
          renderChatTopicBar();
        }

        const nextVisibleMsgs = getFilteredChatMessages();
        let visibleAddedCount = 0;
        for (const m of nextVisibleMsgs) {
          if (newMsgIds.has(m.id) && !prevVisibleIds.has(m.id)) {
            visibleAddedCount += 1;
          }
        }

        if (
          visibleAddedCount > 0 ||
          tracesChanged ||
          badgesChanged ||
          episodesChanged ||
          topicsChanged ||
          msgTopicsChanged
        ) {
          const scrollEl = els.chatStreamScroll;
          const prevScrollTop = scrollEl ? scrollEl.scrollTop : 0;
          const nearBottom = scrollEl
            ? scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight <
              80
            : true;

          renderChatStream();

          if (scrollEl) {
            if (visibleAddedCount > 0) {
              if (nearBottom) {
                scrollChatStreamToBottom(true);
                clearChatUnreadNewPill();
              } else {
                scrollEl.scrollTop = prevScrollTop;
                state.chatUnreadNewCount += visibleAddedCount;
                updateChatNewMsgPill();
              }
            } else {
              scrollEl.scrollTop = prevScrollTop;
            }
          }
        } else if (addedCount > 0 && els.chatStreamStatus) {
          els.chatStreamStatus.textContent = `显示 ${nextVisibleMsgs.length} / ${state.chatMessages.length} 条 · Trace ${state.chatTracesById.size} 条`;
        }
      }
    }

    if (state.chatReplayRunId || !canScheduleChatPoll()) {
      return;
    }
    const listResult = await refreshChatSessionsSilent();
    if (listResult.unauthorized) {
      hitUnauthorized = true;
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
    }
  } catch {
    // silent background poll: ignore transient network errors
  } finally {
    state.chatPollInFlight = false;
    if (!hitUnauthorized && canScheduleChatPoll()) {
      scheduleNextChatPoll();
    }
  }
}

function selectChatSession(sessionKey) {
  if (!sessionKey) return;
  const found =
    state.chatSessions.find((s) => s.session_key === sessionKey) || null;
  state.chatActiveSessionKey = sessionKey;
  state.chatActiveSession = found;
  if (!state.chatReplayRunId) {
    setStoredChatSessionKey(sessionKey);
  }
  state.chatSelectedTraceId = "";
  state.chatMessages = [];
  state.chatEpisodes = [];
  state.chatTopicFilter = null;
  state.chatTopicsMap = new Map();
  state.chatTopicsSignature = "";
  state.chatOldestId = null;
  state.chatHasMore = false;
  state.chatLoadingMore = false;
  state.chatMsgsLoading = false;
  state.chatTracesById = new Map();
  state.chatTracesByMsgId = new Map();
  state.chatCallBadgesByTraceId = new Map();
  state.chatBgReqSeq += 1;
  state.chatBgLoading = false;
  state.chatBgCalls = [];
  state.chatProfileReqSeq += 1;
  closeChatMemberPopover();
  clearChatUnreadNewPill();
  closeChatTraceDrawer();
  renderChatTopicBar();
  renderChatSessionList();
  renderActiveChatHeader();
  void loadChatMessages({ reset: true });
  if (state.chatSubview === "bg") {
    void loadChatBgCalls();
  }
}

function buildChatSessionsParams() {
  const params = new URLSearchParams();
  params.set("chat_type", state.chatTypeFilter || "all");
  if (state.chatSessionQuery) params.set("q", state.chatSessionQuery);
  params.set("limit", "100");
  appendReplayRunIdParam(params);
  return params;
}

async function loadChatSessions({ keepSelection = true, prefetchedRes = null } = {}) {
  const reqSeq = ++state.chatSessionsReqSeq;
  syncChatTypeTabsDom();
  const params = buildChatSessionsParams();
  try {
    const res =
      prefetchedRes || (await apiFetch(`/api/chats?${params.toString()}`));
    if (reqSeq !== state.chatSessionsReqSeq) return false;
    if (res && res.__error) {
      throw res.__error;
    }
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return false;
    }
    if (!res.ok) {
      showToast(res.data?.detail || "加载聊天会话列表失败。", "danger");
      return false;
    }
    const data = res.data || {};
    state.chatSessions = Array.isArray(data.sessions) ? data.sessions : [];
    state.chatSessionsSignature = buildChatSessionsSignature(state.chatSessions);
    const activeStillExists =
      keepSelection &&
      state.chatActiveSessionKey &&
      state.chatSessions.some(
        (s) => s.session_key === state.chatActiveSessionKey
      );
    if (activeStillExists) {
      state.chatActiveSession =
        state.chatSessions.find(
          (s) => s.session_key === state.chatActiveSessionKey
        ) || state.chatActiveSession;
      renderChatSessionList();
      renderActiveChatHeader();
    } else if (state.chatSessions.length > 0 && !state.chatActiveSessionKey) {
      const storedKey = !state.chatReplayRunId ? getStoredChatSessionKey() : "";
      const preferredSession = storedKey
        ? state.chatSessions.find((s) => s.session_key === storedKey)
        : null;
      selectChatSession(
        preferredSession
          ? preferredSession.session_key
          : state.chatSessions[0].session_key
      );
    } else {
      renderChatSessionList();
      renderActiveChatHeader();
    }
    return true;
  } catch (err) {
    showToast(
      `加载聊天会话失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
    return false;
  }
}

async function loadChatMessages({ reset = true } = {}) {
  const sk = state.chatActiveSessionKey;
  if (!sk) return;
  if (!reset && (state.chatLoadingMore || !state.chatHasMore || !state.chatOldestId)) {
    return;
  }
  const reqSeq = ++state.chatMsgsReqSeq;
  state.chatMsgsLoading = true;
  if (!reset) {
    state.chatLoadingMore = true;
    if (els.btnChatLoadMore) {
      els.btnChatLoadMore.disabled = true;
      els.btnChatLoadMore.textContent = "加载中...";
    }
  } else if (els.chatMessagesStream) {
    els.chatMessagesStream.textContent = "";
    const loading = document.createElement("div");
    loading.className = "loading-state";
    loading.textContent = "正在加载对话记录与决策 Trace...";
    els.chatMessagesStream.appendChild(loading);
  }

  const prevScrollHeight = els.chatStreamScroll
    ? els.chatStreamScroll.scrollHeight
    : 0;
  const prevScrollTop = els.chatStreamScroll ? els.chatStreamScroll.scrollTop : 0;

  const params = new URLSearchParams();
  params.set("limit", "50");
  if (state.chatMsgQuery) params.set("q", state.chatMsgQuery);
  if (!reset && state.chatOldestId != null) {
    params.set("before_id", String(state.chatOldestId));
  }
  appendReplayRunIdParam(params);

  try {
    const res = await apiFetch(
      `/api/chats/${encodeURIComponent(sk)}/messages?${params.toString()}`
    );
    if (reqSeq !== state.chatMsgsReqSeq) return;
    if (res.status === 401) {
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok) {
      showToast(res.data?.detail || "加载会话消息失败。", "danger");
      return;
    }
    const data = res.data || {};
    const pageMsgs = Array.isArray(data.messages) ? data.messages : [];
    const pageTraces = Array.isArray(data.traces) ? data.traces : [];
    const pageEpisodes = Array.isArray(data.episodes) ? data.episodes : [];
    const pageTopics = Array.isArray(data.topics) ? data.topics : [];
    const pageMap = data.traces_by_msg_id || {};
    const pageBadgesByTrace =
      data.call_badges_by_trace_id &&
      typeof data.call_badges_by_trace_id === "object"
        ? data.call_badges_by_trace_id
        : {};

    state.chatBotName = data.bot_name || state.chatBotName || "Spectra";
    state.chatBotSelfId = data.bot_self_id || null;
    state.chatHasMore = Boolean(data.has_more);

    const isGroupSession = String(sk || "").startsWith("group:");
    if (reset) {
      state.chatMessages = pageMsgs;
      state.chatEpisodes = isGroupSession ? [] : pageEpisodes;
      mergeChatTopics(pageTopics, { reset: true });
      state.chatOldestId = data.oldest_id ?? null;
      state.chatTracesById = new Map();
      state.chatTracesByMsgId = new Map();
      state.chatCallBadgesByTraceId = new Map();
      clearChatUnreadNewPill();
    } else {
      const existingIds = new Set(state.chatMessages.map((m) => m.id));
      const older = pageMsgs.filter((m) => !existingIds.has(m.id));
      state.chatMessages = [...older, ...state.chatMessages];
      if (isGroupSession) {
        state.chatEpisodes = [];
      } else {
        const epById = new Map();
        for (const ep of [...pageEpisodes, ...state.chatEpisodes]) {
          if (ep && ep.episode_id != null) epById.set(ep.episode_id, ep);
        }
        state.chatEpisodes = Array.from(epById.values()).sort(
          (a, b) => (a.start_msg_id ?? 0) - (b.start_msg_id ?? 0)
        );
      }
      mergeChatTopics(pageTopics, { reset: false });
      if (data.oldest_id != null) state.chatOldestId = data.oldest_id;
    }

    for (const tr of pageTraces) {
      if (tr && tr.trace_id) state.chatTracesById.set(tr.trace_id, tr);
    }
    for (const [mid, tids] of Object.entries(pageMap)) {
      const prev = state.chatTracesByMsgId.get(mid) || [];
      const merged = Array.from(new Set([...prev, ...(Array.isArray(tids) ? tids : [])]));
      state.chatTracesByMsgId.set(mid, merged);
    }
    for (const [tid, list] of Object.entries(pageBadgesByTrace)) {
      if (tid && Array.isArray(list)) {
        state.chatCallBadgesByTraceId.set(tid, list);
      }
    }
    for (const m of state.chatMessages) {
      syncMsgCallBadgesFromMap(m);
    }

    renderChatTopicBar();
    renderChatStream();

    if (els.chatStreamScroll) {
      if (reset) {
        els.chatStreamScroll.scrollTop = els.chatStreamScroll.scrollHeight;
      } else {
        const newScrollHeight = els.chatStreamScroll.scrollHeight;
        els.chatStreamScroll.scrollTop =
          prevScrollTop + Math.max(0, newScrollHeight - prevScrollHeight);
      }
    }
  } catch (err) {
    showToast(
      `加载会话消息失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    if (reqSeq === state.chatMsgsReqSeq) {
      state.chatMsgsLoading = false;
      state.chatLoadingMore = false;
      if (els.btnChatLoadMore) {
        els.btnChatLoadMore.disabled = false;
        els.btnChatLoadMore.textContent = "加载更早消息";
        els.btnChatLoadMore.classList.toggle("hidden", !state.chatHasMore);
      }
    }
  }
}

function getLinkedMsgIdSet(traceId) {
  const set = new Set();
  if (!traceId) return set;
  const tr = state.chatTracesById.get(traceId);
  if (!tr) return set;
  if (typeof tr.reply_db_id === "number") set.add(tr.reply_db_id);
  if (Array.isArray(tr.batch_db_ids)) {
    for (const id of tr.batch_db_ids) {
      if (typeof id === "number") set.add(id);
    }
  }
  return set;
}

function syncMsgCallBadgesFromMap(msg) {
  if (!msg) return false;
  const tids = state.chatTracesByMsgId.get(String(msg.id)) || [];
  const seen = new Set();
  const next = [];
  for (const tid of tids) {
    const list = state.chatCallBadgesByTraceId.get(tid);
    if (!Array.isArray(list)) continue;
    for (const b of list) {
      if (!b || b.id == null || seen.has(b.id)) continue;
      seen.add(b.id);
      next.push(b);
    }
  }
  if (next.length === 0 && Array.isArray(msg.call_badges) && msg.call_badges.length > 0) {
    return false;
  }
  const prev = Array.isArray(msg.call_badges) ? msg.call_badges : [];
  if (JSON.stringify(prev) === JSON.stringify(next)) return false;
  msg.call_badges = next;
  return true;
}

function getFilteredChatMessages() {
  return state.chatMessages.filter((msg) => {
    if (
      state.chatTopicFilter != null &&
      msg.topic_id !== state.chatTopicFilter
    ) {
      return false;
    }
    const tids = state.chatTracesByMsgId.get(String(msg.id)) || [];
    const traces = tids
      .map((id) => state.chatTracesById.get(id))
      .filter(Boolean);
    const badges = Array.isArray(msg.call_badges) ? msg.call_badges : [];
    if (state.chatFilterBotOnly && msg.role !== "assistant" && traces.length === 0) {
      return false;
    }
    if (state.chatCallFilter === "has_calls" && badges.length === 0) {
      return false;
    }
    if (state.chatCallFilter === "errors") {
      const hasBadBadge = badges.some((b) => b && b.status && b.status !== "ok");
      const hasBadTrace = traces.some((tr) =>
        Boolean(tr.error || tr.degraded || tr.reason === "director_degraded")
      );
      if (!hasBadBadge && !hasBadTrace) {
        return false;
      }
    }
    return true;
  });
}

function buildChatTopicRuns(messages) {
  const runs = [];
  if (!Array.isArray(messages) || messages.length === 0) return runs;
  let current = null;
  for (const msg of messages) {
    const tid =
      msg && typeof msg.topic_id === "number" && Number.isFinite(msg.topic_id)
        ? msg.topic_id
        : null;
    if (!current || current.topicId !== tid) {
      current = { topicId: tid, messages: [] };
      runs.push(current);
    }
    current.messages.push(msg);
  }
  return runs;
}

function renderChatStream() {
  if (!els.chatMessagesStream) return;
  els.chatMessagesStream.textContent = "";
  if (els.btnChatLoadMore) {
    els.btnChatLoadMore.classList.toggle("hidden", !state.chatHasMore);
  }

  const allMsgs = state.chatMessages;
  const filtered = getFilteredChatMessages();

  if (els.chatStreamStatus) {
    els.chatStreamStatus.textContent = `显示 ${filtered.length} / ${allMsgs.length} 条 · Trace ${state.chatTracesById.size} 条`;
  }

  if (!filtered.length) {
    const empty = document.createElement("div");
    empty.className = "loading-state";
    empty.textContent = allMsgs.length
      ? "当前筛选条件下暂无匹配消息。"
      : "该会话暂无历史消息记录。";
    els.chatMessagesStream.appendChild(empty);
    return;
  }

  // Determine the last visible user message id for each trace batch so pills attach cleanly
  const lastBatchVisibleMsgId = new Map();
  for (const msg of filtered) {
    if (msg.role === "assistant") continue;
    const tids = state.chatTracesByMsgId.get(String(msg.id)) || [];
    for (const tid of tids) {
      lastBatchVisibleMsgId.set(tid, msg.id);
    }
  }

  const highlightedIds = getLinkedMsgIdSet(state.chatSelectedTraceId);
  const frag = document.createDocumentFragment();
  const isGroupChat = String(state.chatActiveSessionKey || "").startsWith("group:");
  const episodeGroups = isGroupChat
    ? []
    : buildChatEpisodeGroups(filtered);

  const buildMsgRow = (msg) => {
    const tids = state.chatTracesByMsgId.get(String(msg.id)) || [];
    const linkedTraces = tids
      .map((id) => state.chatTracesById.get(id))
      .filter(Boolean);

    const isBot = msg.role === "assistant";
    const isRecalled = msg.recalled === true;
    const primaryTrace = linkedTraces[0] || null;
    const row = document.createElement("div");
    row.className = "chat-msg-row";
    row.dataset.msgId = String(msg.id);
    if (!isBot && msg.user_id) row.dataset.chatUserId = String(msg.user_id);
    if (isBot) row.classList.add("is-bot");
    if (isRecalled) row.classList.add("is-recalled");
    if (linkedTraces.length > 0) row.classList.add("has-trace");
    if (highlightedIds.has(msg.id)) row.classList.add("trace-highlighted");

    const avatar = document.createElement("img");
    avatar.className = "chat-avatar";
    avatar.alt = isBot ? state.chatBotName : msg.sender_name || msg.user_id || "";
    const avatarUid = isBot
      ? state.chatBotSelfId || msg.user_id || state.chatBotName
      : msg.user_id || msg.sender_name;
    bindAvatarImgSrc(avatar, "user", avatarUid);

    const col = document.createElement("div");
    col.className = "chat-msg-col";

    const meta = document.createElement("div");
    meta.className = "chat-msg-meta";
    const sender = document.createElement("span");
    sender.className = "chat-msg-sender";
    sender.textContent = isBot
      ? state.chatBotName || msg.sender_name || "Spectra"
      : msg.sender_name || msg.user_id || "未知用户";
    if (!isBot && msg.user_id) {
      sender.title = `QQ: ${msg.user_id}（点击查看画像资料卡）`;
      avatar.title = `点击查看 ${msg.sender_name || msg.user_id} 的画像资料卡`;
      avatar.classList.add("is-profile-clickable");
      sender.classList.add("is-profile-clickable");
      avatar.dataset.profileAnchorUid = String(msg.user_id);
      sender.dataset.profileAnchorUid = String(msg.user_id);
      const openMemberCard = (ev) => {
        ev.stopPropagation();
        const activeGid =
          isGroupChat && state.chatActiveSession?.group_id
            ? String(state.chatActiveSession.group_id)
            : "";
        void openChatMemberPopover(
          ev.currentTarget,
          String(msg.user_id),
          activeGid,
          String(msg.sender_name || ""),
          msg.id
        );
      };
      avatar.addEventListener("click", openMemberCard);
      sender.addEventListener("click", openMemberCard);
    }
    const time = document.createElement("span");
    time.textContent = formatChatTime(msg.created_at, false);
    meta.appendChild(sender);
    if (!isBot && msg.sender_is_bot === true) {
      meta.appendChild(makeChatSenderBotBadge());
    }
    meta.appendChild(time);
    const msgUuid = String(msg.msg_uuid || "").trim();
    if (msgUuid) {
      const uuidBtn = document.createElement("button");
      uuidBtn.type = "button";
      uuidBtn.className = "chat-msg-uuid-btn mono";
      uuidBtn.dataset.msgUuid = msgUuid;
      const shortUuidLabel = msgUuid.length > 10 ? `${msgUuid.slice(0, 10)}…` : msgUuid;
      uuidBtn.textContent = shortUuidLabel;
      uuidBtn.title = `消息 ID：${msgUuid}（点击复制）`;
      uuidBtn.setAttribute("aria-label", `复制消息 ID ${msgUuid}`);
      uuidBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        void copyTextToClipboard(msgUuid, "消息 ID").then((ok) => {
          if (!ok) return;
          uuidBtn.classList.add("is-copied");
          uuidBtn.textContent = "已复制";
          if (uuidBtn._copyTimer) clearTimeout(uuidBtn._copyTimer);
          uuidBtn._copyTimer = setTimeout(() => {
            uuidBtn.classList.remove("is-copied");
            uuidBtn.textContent = shortUuidLabel;
          }, 1200);
        });
      });
      meta.appendChild(uuidBtn);
    }
    if (isRecalled) {
      meta.appendChild(makeChatBadge("已撤回", "is-recalled"));
    }

    if (typeof msg.topic_id === "number") {
      const topic = state.chatTopicsMap.get(msg.topic_id) || null;
      const topicBtn = document.createElement("button");
      topicBtn.type = "button";
      topicBtn.className = `chat-topic-pill is-inline topic-color-${getTopicColorIndex(
        msg.topic_id
      )}`;
      if (topic && topic.status !== "active") {
        topicBtn.classList.add("is-archived");
      }
      if (state.chatTopicFilter === msg.topic_id) {
        topicBtn.classList.add("is-selected");
      }
      topicBtn.textContent = topic?.title
        ? `#${msg.topic_id} ${topic.title}`
        : `#${msg.topic_id}`;
      topicBtn.title = formatTopicTooltip(topic, msg.topic_id, {
        clickable: true,
      });
      topicBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        toggleChatTopicFilter(msg.topic_id);
      });
      meta.appendChild(topicBtn);
    }

    if (isBot && primaryTrace) {
      if (primaryTrace.dry_run) {
        meta.appendChild(makeChatBadge("DRY-RUN 未发往 QQ", "is-dryrun"));
      }
      if (primaryTrace.source === "proactive") {
        meta.appendChild(makeChatBadge("主动私聊", "is-source"));
      } else if (primaryTrace.source === "poke") {
        meta.appendChild(makeChatBadge("拍一拍", "is-source"));
      }
    }

    const bubble = document.createElement("div");
    bubble.className = "chat-bubble";
    if (isBot && primaryTrace?.dry_run) bubble.classList.add("is-dryrun");
    const hasMedia = Array.isArray(msg.media) && msg.media.length > 0;
    const displayContent = hasMedia
      ? stripRedundantMediaText(msg.content, msg.media)
      : msg.content;
    if (isRecalled && !hasMedia && !String(displayContent || "").trim()) {
      const recalledWrap = document.createElement("div");
      recalledWrap.className = "chat-bubble-text is-recalled-placeholder";
      recalledWrap.textContent = "（该消息已撤回）";
      bubble.appendChild(recalledWrap);
    } else if (!hasMedia || displayContent) {
      const textWrap = document.createElement("div");
      textWrap.className = "chat-bubble-text";
      renderBubbleContent(textWrap, displayContent);
      if (textWrap.childNodes.length > 0 || !hasMedia) {
        bubble.appendChild(textWrap);
      }
    }
    renderBubbleMedia(bubble, msg.media);
    if (primaryTrace) {
      bubble.title = "点击查看全链路 Trace 透视";
      bubble.addEventListener("click", () => selectChatTrace(primaryTrace.trace_id));
    }

    col.append(meta, bubble);

    const pillsToShow = linkedTraces.filter(
      (tr) => isBot || lastBatchVisibleMsgId.get(tr.trace_id) === msg.id
    );
    if (pillsToShow.length > 0) {
      const pillsWrap = document.createElement("div");
      pillsWrap.className = "chat-trace-pills";
      for (const tr of pillsToShow) {
        const { label, cls } = getTracePillMeta(tr);
        const pill = document.createElement("button");
        pill.type = "button";
        pill.className = `chat-trace-pill ${cls}`;
        if (tr.trace_id === state.chatSelectedTraceId) {
          pill.classList.add("is-active");
        }
        pill.textContent = label;
        pill.title = `Trace ID: ${tr.trace_id}`;
        pill.addEventListener("click", (ev) => {
          ev.stopPropagation();
          selectChatTrace(tr.trace_id);
        });
        pillsWrap.appendChild(pill);
      }
      col.appendChild(pillsWrap);
    }

    const msgBadges = Array.isArray(msg.call_badges) ? msg.call_badges : [];
    const shownTids = new Set(pillsToShow.map((tr) => tr.trace_id));
    const badgesToShow =
      shownTids.size > 0
        ? msgBadges.filter((b) => !b.trace_id || shownTids.has(b.trace_id))
        : isBot || linkedTraces.length === 0
          ? msgBadges
          : [];
    if (badgesToShow.length > 0) {
      const badgesWrap = document.createElement("div");
      badgesWrap.className = "chat-call-badges";
      for (const b of badgesToShow) {
        const scMeta = getModelCallSceneMeta(b.scene, b.role_label);
        const stMeta = formatModelCallStatus(b);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `chat-call-badge ${scMeta.cls}${stMeta.isError ? " is-error" : ""}`;
        const latStr = formatLatencyShort(b.latency_ms);
        btn.textContent = stMeta.isError
          ? `${scMeta.icon} ${stMeta.short}${b.status === "timeout" && latStr ? ` ${latStr}` : ""}`
          : `${scMeta.icon} ${latStr || "0ms"}`;
        btn.title = `${scMeta.label} · ${b.model || "unknown"} · ${stMeta.label} · ${latStr || "0ms"}`;
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          const targetTid = b.trace_id || primaryTrace?.trace_id || "";
          if (targetTid) {
            void selectChatTrace(targetTid, { tab: "calls", callId: b.id });
          } else {
            void openModelCallDetailModal(b.id);
          }
        });
        badgesWrap.appendChild(btn);
      }
      col.appendChild(badgesWrap);
    }

    row.append(avatar, col);
    return row;
  };

  if (isGroupChat) {
    const topicRuns = buildChatTopicRuns(filtered);
    for (const run of topicRuns) {
      if (run.topicId == null) {
        for (const msg of run.messages) {
          frag.appendChild(buildMsgRow(msg));
        }
        continue;
      }
      const topic = state.chatTopicsMap.get(run.topicId) || null;
      const band = document.createElement("div");
      band.className = `chat-topic-band chat-topic-band--c${getTopicColorIndex(
        run.topicId
      )}`;
      band.dataset.topicId = String(run.topicId);
      if (topic && topic.status === "archived") {
        band.classList.add("is-archived");
      }
      if (state.chatTopicFilter === run.topicId) {
        band.classList.add("is-filtered-active");
      }
      for (const msg of run.messages) {
        band.appendChild(buildMsgRow(msg));
      }
      frag.appendChild(band);
    }
  } else {
    let bandIndex = 0;
    for (const group of episodeGroups) {
      if (!group.episode) {
        for (const msg of group.messages) {
          frag.appendChild(buildMsgRow(msg));
        }
        continue;
      }
      const ep = group.episode;
      const band = document.createElement("section");
      band.className = `chat-episode-band ${
        bandIndex % 2 === 0 ? "chat-episode-band--a" : "chat-episode-band--b"
      }`;
      bandIndex += 1;

      const head = document.createElement("div");
      head.className = "chat-episode-band-head";
      const startClock = formatEpisodeClock(ep.started_at || group.messages[0]?.created_at);
      const reasonText = formatEpisodeReason(ep.open_reason, ep.continuity_probability);
      const headParts = [`话题 #${ep.episode_id}`];
      if (startClock) headParts.push(`开始于 ${startClock}`);
      if (reasonText) headParts.push(reasonText);
      const headTitle = document.createElement("span");
      headTitle.textContent = headParts.join(" · ");
      head.appendChild(headTitle);

      const body = document.createElement("div");
      body.className = "chat-episode-band-body";
      for (const msg of group.messages) {
        body.appendChild(buildMsgRow(msg));
      }

      const foot = document.createElement("div");
      foot.className = "chat-episode-band-foot";
      const footText = document.createElement("span");
      footText.textContent = ep.is_active
        ? `当前活跃话题 · 共 ${group.messages.length} 条`
        : `话题 #${ep.episode_id} 结束 · 共 ${group.messages.length} 条`;
      foot.appendChild(footText);

      band.append(head, body, foot);
      frag.appendChild(band);
    }
  }

  els.chatMessagesStream.appendChild(frag);
}

function closeChatTraceDrawer() {
  state.chatSelectedTraceId = "";
  state.chatSelectedCallId = null;
  state.chatDrawerMode = "trace";
  state.chatProfileReqSeq += 1;
  if (els.chatTraceDrawer) els.chatTraceDrawer.classList.add("collapsed");
  if (els.chatResizerRight) els.chatResizerRight.classList.add("hidden");
  if (els.btnChatCopyTraceId) els.btnChatCopyTraceId.classList.add("hidden");
  if (els.btnChatCopyLlmMsgs) els.btnChatCopyLlmMsgs.classList.add("hidden");
  if (els.btnChatTraceExpand) els.btnChatTraceExpand.classList.add("hidden");
  if (els.chatDrawerTabs) els.chatDrawerTabs.classList.remove("hidden");
  if (els.chatDrawerTitle) els.chatDrawerTitle.textContent = "全链路 Trace 透视";
  renderChatStream();
}

function setChatDrawerHeaderMode(mode, titleText) {
  state.chatDrawerMode = mode;
  if (els.chatDrawerTitle) {
    els.chatDrawerTitle.textContent = titleText || "全链路 Trace 透视";
  }
  const isProfile = mode === "profile";
  if (els.chatDrawerTabs) {
    els.chatDrawerTabs.classList.toggle("hidden", isProfile);
  }
  if (isProfile) {
    if (els.btnChatCopyTraceId) els.btnChatCopyTraceId.classList.add("hidden");
    if (els.btnChatCopyLlmMsgs) els.btnChatCopyLlmMsgs.classList.add("hidden");
    if (els.btnChatTraceExpand) els.btnChatTraceExpand.classList.add("hidden");
  }
}

async function openChatProfileDrawer() {
  const sess = state.chatActiveSession;
  if (!sess) return;
  const isGrp = sess.chat_type === "group";
  const isAlreadyOpen =
    state.chatDrawerMode === "profile" &&
    els.chatTraceDrawer &&
    !els.chatTraceDrawer.classList.contains("collapsed");
  if (isAlreadyOpen) {
    closeChatTraceDrawer();
    return;
  }

  state.chatSelectedTraceId = "";
  state.chatSelectedCallId = null;
  const reqSeq = ++state.chatProfileReqSeq;
  const expectedKey = sess.session_key;

  setChatDrawerHeaderMode("profile", isGrp ? "群聊画像" : "私聊深度画像");
  if (els.chatTraceDrawer) els.chatTraceDrawer.classList.remove("collapsed");
  if (els.chatResizerRight) els.chatResizerRight.classList.remove("hidden");
  reclampChatColumns();
  renderChatStream();

  if (els.chatDrawerMeta) {
    els.chatDrawerMeta.textContent = "";
    els.chatDrawerMeta.appendChild(
      makeChatBadge(isGrp ? `群 ${sess.group_id}` : `QQ ${sess.user_id}`, isGrp ? "is-group" : "is-private")
    );
  }
  if (els.chatDrawerBody) {
    els.chatDrawerBody.textContent = "";
    const ld = document.createElement("div");
    ld.className = "loading-state";
    ld.textContent = isGrp ? "正在加载群聊画像与成员统计..." : "正在加载私聊深度画像...";
    els.chatDrawerBody.appendChild(ld);
  }

  try {
    const baseUrl = isGrp
      ? `/api/profiles/group/${encodeURIComponent(String(sess.group_id || ""))}`
      : `/api/profiles/user/${encodeURIComponent(String(sess.user_id || ""))}?scope=private`;
    const url = withReplayRunIdUrl(baseUrl);
    const res = await apiFetch(url);
    if (
      reqSeq !== state.chatProfileReqSeq ||
      state.chatDrawerMode !== "profile" ||
      state.chatActiveSessionKey !== expectedKey
    ) {
      return;
    }
    if (res.status === 401) {
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok) {
      if (els.chatDrawerBody) {
        els.chatDrawerBody.textContent = "";
        const err = document.createElement("div");
        err.className = "profile-empty-hint";
        err.textContent = res.data?.detail || "加载画像失败。";
        els.chatDrawerBody.appendChild(err);
      }
      return;
    }
    if (isGrp) {
      renderChatGroupProfileDrawer(res.data || {}, sess);
    } else {
      renderChatPrivateProfileDrawer(res.data || {}, sess);
    }
  } catch (err) {
    if (reqSeq !== state.chatProfileReqSeq || state.chatDrawerMode !== "profile") {
      return;
    }
    if (els.chatDrawerBody) {
      els.chatDrawerBody.textContent = "";
      const box = document.createElement("div");
      box.className = "profile-empty-hint";
      box.textContent = `加载画像失败：${err instanceof Error ? err.message : String(err)}`;
      els.chatDrawerBody.appendChild(box);
    }
  }
}

function renderChatGroupProfileDrawer(data, sess) {
  if (!els.chatDrawerBody || !els.chatDrawerMeta) return;
  const gid = String(data.group_id || sess.group_id || "").trim();
  const profile = data.profile || null;
  const memberTotal = Number(data.member_total || 0);
  const profiledCount = Number(data.profiled_member_count || 0);
  const apiGroupName = normalizeKnownGroupName(data.group_name, gid);
  const sessGroupName = normalizeKnownGroupName(sess?.display_name, gid);
  const displayGroupName =
    apiGroupName || sessGroupName || getKnownGroupDisplayName(gid);

  els.chatDrawerMeta.textContent = "";
  els.chatDrawerMeta.appendChild(makeChatBadge(`群 ${gid}`, "is-group"));
  els.chatDrawerMeta.appendChild(
    makeChatBadge(`已沉淀 ${profiledCount} / 共 ${memberTotal} 人`)
  );
  if (profile?.updated_at) {
    els.chatDrawerMeta.appendChild(
      makeChatBadge(`更新于 ${formatBindingTimestamp(profile.updated_at)}`)
    );
  }

  els.chatDrawerBody.textContent = "";
  const wrap = document.createElement("div");
  wrap.className = "chat-profile-drawer-wrap";

  const head = document.createElement("div");
  head.className = "chat-profile-drawer-head";
  const avatar = document.createElement("img");
  avatar.className = "chat-profile-drawer-avatar";
  avatar.alt = displayGroupName || gid;
  bindAvatarImgSrc(avatar, "group", gid);
  const titleCol = document.createElement("div");
  titleCol.className = "chat-profile-drawer-title-col";
  const nameEl = document.createElement("div");
  nameEl.className = "chat-profile-drawer-name";
  nameEl.textContent = displayGroupName || `群聊 ${gid}`;
  const subEl = document.createElement("div");
  subEl.className = "chat-profile-drawer-sub mono";
  subEl.textContent = `群号 ${gid} · 成员画像 ${profiledCount}/${memberTotal}`;
  titleCol.append(nameEl, subEl);
  head.append(avatar, titleCol);
  wrap.appendChild(head);

  const bodySection = document.createElement("div");
  bodySection.className = "chat-profile-drawer-section";
  if (profile) {
    const summaryText = String(profile.summary || "").trim();
    if (summaryText) {
      const slotsHost = document.createElement("div");
      renderStructuredProfile(slotsHost, summaryText);
      bodySection.appendChild(slotsHost);
    } else {
      const hasLegacy = Boolean(
        String(profile.interaction_style || "").trim() ||
          String(profile.frequent_topics || "").trim() ||
          String(profile.taboos_and_boundaries || "").trim() ||
          String(profile.member_notes || "").trim()
      );
      if (hasLegacy) {
        bodySection.append(
          makeProfileField("互动风格", profile.interaction_style),
          makeProfileField("高频话题", profile.frequent_topics),
          makeProfileField("雷区与边界", profile.taboos_and_boundaries),
          makeProfileField("成员印象备注", profile.member_notes)
        );
      } else {
        const hint = document.createElement("div");
        hint.className = "profile-empty-hint";
        hint.textContent = "该群暂未沉淀群聊画像（消息较少或尚未到 04:00 合成）。";
        bodySection.appendChild(hint);
      }
    }
  } else {
    const hint = document.createElement("div");
    hint.className = "profile-empty-hint";
    hint.textContent = "该群暂未沉淀群聊画像（消息较少或尚未到 04:00 合成）。";
    bodySection.appendChild(hint);
  }
  wrap.appendChild(bodySection);

  if (!state.chatReplayRunId && !data?.read_only) {
    const actions = document.createElement("div");
    actions.className = "chat-profile-drawer-actions";
    const jumpBtn = document.createElement("button");
    jumpBtn.type = "button";
    jumpBtn.className = "btn btn-primary btn-sm";
    jumpBtn.textContent = "在记忆库查看本群全员画像";
    jumpBtn.addEventListener("click", () => {
      jumpToMemories({ tab: "groups", groupId: gid });
    });
    actions.appendChild(jumpBtn);
    wrap.appendChild(actions);
  }

  els.chatDrawerBody.appendChild(wrap);
}

function renderChatPrivateProfileDrawer(data, sess) {
  if (!els.chatDrawerBody || !els.chatDrawerMeta) return;
  const uid = String(data.user_id || sess.user_id || "");
  const affCfg = data.affinity_config || {};

  els.chatDrawerMeta.textContent = "";
  els.chatDrawerMeta.appendChild(makeChatBadge(`QQ ${uid}`, "is-private"));
  if (data.updated_at) {
    els.chatDrawerMeta.appendChild(
      makeChatBadge(`更新于 ${formatBindingTimestamp(data.updated_at)}`)
    );
  }

  els.chatDrawerBody.textContent = "";
  const wrap = document.createElement("div");
  wrap.className = "chat-profile-drawer-wrap";

  const head = document.createElement("div");
  head.className = "chat-profile-drawer-head";
  const avatar = document.createElement("img");
  avatar.className = "chat-profile-drawer-avatar";
  avatar.alt = sess.display_name || uid;
  bindAvatarImgSrc(avatar, "user", uid);
  const titleCol = document.createElement("div");
  titleCol.className = "chat-profile-drawer-title-col";
  const nameEl = document.createElement("div");
  nameEl.className = "chat-profile-drawer-name";
  nameEl.textContent = sess.display_name || `用户 ${uid}`;
  const subEl = document.createElement("div");
  subEl.className = "chat-profile-drawer-sub";
  const uidSpan = document.createElement("span");
  uidSpan.className = "mono";
  uidSpan.textContent = `QQ ${uid}`;
  subEl.appendChild(uidSpan);
  const aliases = Array.isArray(data.aliases) ? data.aliases : [];
  for (const alias of aliases) {
    subEl.appendChild(makeDiaryBadge(alias, "sticker-chip"));
  }
  titleCol.append(nameEl, subEl);
  head.append(avatar, titleCol);
  wrap.appendChild(head);

  wrap.appendChild(buildAffinityEditorBar(data, affCfg, { compact: true }));

  const detailedSection = document.createElement("div");
  detailedSection.className = "chat-profile-drawer-section";
  const detailedTitle = document.createElement("div");
  detailedTitle.className = "chat-profile-drawer-section-title";
  detailedTitle.textContent = "私聊深度画像（私密）";
  detailedSection.appendChild(detailedTitle);
  const detailedText = String(data.detailed_profile || "").trim();
  if (detailedText) {
    const detailedHost = document.createElement("div");
    renderStructuredProfile(detailedHost, detailedText);
    detailedSection.appendChild(detailedHost);
  } else {
    const hint = document.createElement("div");
    hint.className = "profile-empty-hint";
    hint.textContent = "暂未沉淀私聊深度画像（私聊消息较少或尚未到 04:00 合成）。";
    detailedSection.appendChild(hint);
  }
  wrap.appendChild(detailedSection);

  const briefSection = document.createElement("div");
  briefSection.className = "chat-profile-drawer-section";
  const briefTitle = document.createElement("div");
  briefTitle.className = "chat-profile-drawer-section-title";
  briefTitle.textContent = "公开简版画像";
  briefSection.appendChild(briefTitle);
  const briefText = String(data.brief_profile || "").trim();
  if (briefText) {
    const briefHost = document.createElement("div");
    renderStructuredProfile(briefHost, briefText);
    briefSection.appendChild(briefHost);
  } else {
    const hint = document.createElement("div");
    hint.className = "profile-empty-hint";
    hint.textContent = "暂未沉淀公开简版画像。";
    briefSection.appendChild(hint);
  }
  wrap.appendChild(briefSection);

  if (!state.chatReplayRunId && !data?.read_only) {
    const actions = document.createElement("div");
    actions.className = "chat-profile-drawer-actions";
    const jumpBtn = document.createElement("button");
    jumpBtn.type = "button";
    jumpBtn.className = "btn btn-primary btn-sm";
    jumpBtn.textContent = "在记忆库查看此人";
    jumpBtn.addEventListener("click", () => {
      jumpToMemories({ tab: "users", groupId: "", userId: uid });
    });
    actions.appendChild(jumpBtn);
    wrap.appendChild(actions);
  }

  els.chatDrawerBody.appendChild(wrap);
}

function closeChatMemberPopover() {
  state.profilePopoverReqSeq += 1;
  state.profilePopoverOpen = false;
  if (els.chatMemberPopover) {
    els.chatMemberPopover.classList.add("hidden");
    els.chatMemberPopover.textContent = "";
  }
}

function isRectUsableInViewport(rect) {
  if (!rect) return false;
  if (!(rect.width > 0 || rect.height > 0)) return false;
  return (
    rect.right > 0 &&
    rect.left < window.innerWidth &&
    rect.bottom > 0 &&
    rect.top < window.innerHeight
  );
}

function resolvePopoverAnchorRect(anchorOrCtx) {
  if (!anchorOrCtx) return null;
  const isElement = typeof Element !== "undefined" && anchorOrCtx instanceof Element;
  const ctx = isElement ? { anchorEl: anchorOrCtx } : anchorOrCtx;
  const anchorEl = ctx.anchorEl || null;

  if (anchorEl && anchorEl.isConnected) {
    const liveRect = anchorEl.getBoundingClientRect();
    if (liveRect.width > 0 || liveRect.height > 0) {
      return liveRect;
    }
  }

  const stream = els.chatMessagesStream;
  if (stream) {
    if (ctx.msgDbId) {
      const rows = stream.querySelectorAll("[data-msg-id]");
      for (const row of rows) {
        if (row.getAttribute("data-msg-id") === String(ctx.msgDbId)) {
          const candidate = row.querySelector(".is-profile-clickable");
          if (candidate && candidate.isConnected) {
            const r = candidate.getBoundingClientRect();
            if (r.width > 0 || r.height > 0) {
              ctx.anchorEl = candidate;
              return r;
            }
          }
          break;
        }
      }
    }
    if (ctx.userId) {
      const candidates = stream.querySelectorAll(".is-profile-clickable");
      let firstValid = null;
      for (const candidate of candidates) {
        if (candidate.dataset?.profileAnchorUid !== String(ctx.userId)) continue;
        const r = candidate.getBoundingClientRect();
        if (isRectUsableInViewport(r)) {
          ctx.anchorEl = candidate;
          return r;
        }
        if (!firstValid && (r.width > 0 || r.height > 0)) {
          firstValid = { el: candidate, rect: r };
        }
      }
      if (firstValid) {
        ctx.anchorEl = firstValid.el;
        return firstValid.rect;
      }
    }
  }

  if (isRectUsableInViewport(ctx.fallbackRect)) {
    return ctx.fallbackRect;
  }
  return null;
}

function positionPopoverNearAnchor(popoverEl, anchorOrCtx) {
  if (!popoverEl) return;
  const margin = 12;
  const popWidth = Math.min(360, window.innerWidth - margin * 2);
  popoverEl.style.width = `${popWidth}px`;
  popoverEl.style.left = `${margin}px`;
  popoverEl.style.top = `${margin}px`;
  const popRect = popoverEl.getBoundingClientRect();

  const rect = resolvePopoverAnchorRect(anchorOrCtx);
  if (!rect) {
    const centeredLeft = Math.max(margin, (window.innerWidth - popRect.width) / 2);
    const centeredTop = Math.max(margin, (window.innerHeight - popRect.height) / 2);
    popoverEl.style.left = `${Math.round(centeredLeft)}px`;
    popoverEl.style.top = `${Math.round(centeredTop)}px`;
    return;
  }

  let left = rect.right + 10;
  if (left + popRect.width > window.innerWidth - margin) {
    left = rect.left - popRect.width - 10;
  }
  if (left < margin) {
    left = Math.max(margin, window.innerWidth - popRect.width - margin);
  }

  let top = rect.top - 8;
  if (top + popRect.height > window.innerHeight - margin) {
    top = window.innerHeight - popRect.height - margin;
  }
  if (top < margin) {
    top = margin;
  }

  popoverEl.style.left = `${Math.round(left)}px`;
  popoverEl.style.top = `${Math.round(top)}px`;
}

async function openChatMemberPopover(
  anchorEl,
  userId,
  groupId,
  fallbackName = "",
  msgDbId = null
) {
  const pop = els.chatMemberPopover;
  if (!pop || !userId) return;
  const reqSeq = ++state.profilePopoverReqSeq;
  state.profilePopoverOpen = true;

  const rawRect =
    anchorEl && anchorEl.isConnected ? anchorEl.getBoundingClientRect() : null;
  const fallbackRect =
    rawRect && (rawRect.width > 0 || rawRect.height > 0)
      ? {
          left: rawRect.left,
          right: rawRect.right,
          top: rawRect.top,
          bottom: rawRect.bottom,
          width: rawRect.width,
          height: rawRect.height,
        }
      : null;
  const anchorCtx = {
    anchorEl,
    userId: String(userId || ""),
    msgDbId: msgDbId != null ? String(msgDbId) : "",
    fallbackRect,
  };

  pop.textContent = "";
  pop.classList.remove("hidden");
  const loading = document.createElement("div");
  loading.className = "loading-state";
  loading.textContent = `正在加载 ${fallbackName || userId} 的资料卡...`;
  pop.appendChild(loading);
  positionPopoverNearAnchor(pop, anchorCtx);

  try {
    const params = new URLSearchParams({ scope: "group" });
    if (groupId) params.set("group_id", groupId);
    appendReplayRunIdParam(params);
    const res = await apiFetch(
      `/api/profiles/user/${encodeURIComponent(userId)}?${params.toString()}`
    );
    if (reqSeq !== state.profilePopoverReqSeq || !state.profilePopoverOpen) {
      return;
    }
    if (res.status === 401) {
      closeChatMemberPopover();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok) {
      pop.textContent = "";
      const err = document.createElement("div");
      err.className = "profile-empty-hint";
      err.textContent = res.data?.detail || "加载用户资料卡失败。";
      pop.appendChild(err);
      positionPopoverNearAnchor(pop, anchorCtx);
      return;
    }

    const u = res.data || {};
    const affCfg = u.affinity_config || {};
    pop.textContent = "";

    const head = document.createElement("div");
    head.className = "chat-member-popover-head";

    const avatar = document.createElement("img");
    avatar.className = "chat-member-popover-avatar";
    avatar.alt = u.group_latest_name || fallbackName || userId;
    bindAvatarImgSrc(avatar, "user", userId);

    const info = document.createElement("div");
    info.className = "chat-member-popover-info";

    const nameRow = document.createElement("div");
    nameRow.className = "chat-member-popover-name-row";
    const displayName =
      String(u.group_latest_name || "").trim() ||
      String(fallbackName || "").trim() ||
      `用户 ${userId}`;
    const nameEl = document.createElement("span");
    nameEl.className = "chat-member-popover-name";
    nameEl.textContent = displayName;
    nameRow.appendChild(nameEl);
    if (u.is_bot === true) {
      nameRow.appendChild(makeDiaryBadge("机器人", "pill bot-identity-badge"));
    }
    const aliases = Array.isArray(u.aliases) ? u.aliases : [];
    for (const alias of aliases.slice(0, 3)) {
      if (alias && alias !== displayName) {
        nameRow.appendChild(makeDiaryBadge(alias, "sticker-chip"));
      }
    }

    const uidEl = document.createElement("div");
    uidEl.className = "chat-member-popover-uid mono";
    uidEl.textContent = `QQ ${userId}`;

    const stats = document.createElement("div");
    stats.className = "chat-member-popover-stats mono";
    if (groupId && Number.isFinite(Number(u.group_msg_count))) {
      stats.appendChild(makeDiaryBadge(`本群发言 ${u.group_msg_count} 条`, "pill mono"));
    }
    if (u.group_last_active_at) {
      stats.appendChild(
        makeDiaryBadge(
          `最近活跃 ${formatBindingTimestamp(u.group_last_active_at)}`,
          "pill mono"
        )
      );
    }

    info.append(nameRow, uidEl);
    if (stats.childNodes.length > 0) {
      info.appendChild(stats);
    }

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "icon-btn";
    closeBtn.title = "关闭资料卡";
    closeBtn.setAttribute("aria-label", "关闭资料卡");
    closeBtn.textContent = "×";
    closeBtn.addEventListener("click", closeChatMemberPopover);

    head.append(avatar, info, closeBtn);
    pop.appendChild(head);

    pop.appendChild(buildAffinityEditorBar(u, affCfg, { compact: true }));
    pop.appendChild(
      buildBotStatusBar(u, {
        onUpdated: (updated) => {
          u.is_bot = Boolean(updated.is_bot);
          u.is_bot_locked = Boolean(updated.is_bot_locked);
          u.is_bot_reason = String(updated.is_bot_reason || "");
          u.bot_evidence_count = Number(updated.bot_evidence_count || 0);
          syncChatStreamUserBotBadges(userId, u.is_bot);
          void openChatMemberPopover(
            anchorEl,
            userId,
            groupId,
            fallbackName,
            msgDbId
          );
        },
      })
    );

    const briefText = String(u.brief_profile || "").trim();
    if (u.has_profile && briefText) {
      const slotsHost = document.createElement("div");
      renderStructuredProfile(slotsHost, briefText);
      pop.appendChild(slotsHost);
    } else {
      const hint = document.createElement("div");
      hint.className = "profile-empty-hint";
      hint.textContent = "暂未沉淀画像（发言较少或尚未到 04:00 合成）";
      pop.appendChild(hint);
    }

    if (!state.chatReplayRunId && !u?.read_only) {
      const footer = document.createElement("div");
      footer.className = "chat-member-popover-footer";
      const jumpBtn = document.createElement("button");
      jumpBtn.type = "button";
      jumpBtn.className = "btn btn-secondary btn-sm";
      jumpBtn.textContent = "在记忆库查看此人";
      jumpBtn.addEventListener("click", () => {
        jumpToMemories({ tab: "users", groupId: "", userId: String(userId) });
      });
      footer.appendChild(jumpBtn);
      pop.appendChild(footer);
    }

    positionPopoverNearAnchor(pop, anchorCtx);
  } catch (err) {
    if (reqSeq !== state.profilePopoverReqSeq || !state.profilePopoverOpen) {
      return;
    }
    pop.textContent = "";
    const box = document.createElement("div");
    box.className = "profile-empty-hint";
    box.textContent = `加载资料卡失败：${err instanceof Error ? err.message : String(err)}`;
    pop.appendChild(box);
    positionPopoverNearAnchor(pop, anchorCtx);
  }
}

function buildBotStatusBar(u, { onUpdated, readOnly = false } = {}) {
  const bar = document.createElement("div");
  bar.className = "bot-status-bar";

  const meta = document.createElement("div");
  meta.className = "bot-status-meta";

  const statusLabel = document.createElement("span");
  statusLabel.className = "bot-status-label";
  statusLabel.textContent = u.is_bot === true ? "身份：外部机器人" : "身份：群友（真人）";
  meta.appendChild(statusLabel);

  if (u.is_bot_locked === true) {
    meta.appendChild(makeDiaryBadge("已锁定", "pill bot-locked-badge"));
  }
  bar.appendChild(meta);

  if (u.is_bot === true && u.is_bot_reason) {
    const reasonEl = document.createElement("div");
    reasonEl.className = "bot-status-reason";
    reasonEl.textContent = `判定原因：${String(u.is_bot_reason)}`;
    bar.appendChild(reasonEl);
  }

  if (
    readOnly ||
    Boolean(u?.read_only) ||
    (state.activePage === "chats" && Boolean(state.chatReplayRunId))
  ) {
    return bar;
  }

  const actions = document.createElement("div");
  actions.className = "bot-status-actions";

  const statusMsg = document.createElement("span");
  statusMsg.className = "bot-status-msg";

  const sendUpdate = async (payload, btnEl) => {
    btnEl.disabled = true;
    statusMsg.textContent = "保存中...";
    try {
      const res = await apiFetch(
        `/api/profiles/user/${encodeURIComponent(String(u.user_id || ""))}/bot-status`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );
      if (res.status === 401) {
        btnEl.disabled = false;
        statusMsg.textContent = "";
        openAuthModal("访问令牌无效或已过期，请重新验证。");
        return;
      }
      if (!res.ok) {
        statusMsg.textContent = res.data?.detail || "更新失败";
        btnEl.disabled = false;
        return;
      }
      if (typeof onUpdated === "function") {
        onUpdated(res.data || {});
      }
    } catch (err) {
      statusMsg.textContent = err instanceof Error ? err.message : String(err);
      btnEl.disabled = false;
    }
  };

  const toggleBtn = document.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.className = "btn btn-secondary btn-sm";
  if (u.is_bot === true) {
    toggleBtn.textContent = "恢复为真人";
    toggleBtn.addEventListener("click", () => {
      sendUpdate({ is_bot: false, locked: true, reason: "人工恢复为真人" }, toggleBtn);
    });
  } else {
    toggleBtn.textContent = "标记为机器人";
    if (u.is_owner === true) {
      toggleBtn.disabled = true;
      toggleBtn.title = "主人账号不可标记为机器人";
    } else {
      toggleBtn.addEventListener("click", () => {
        sendUpdate({ is_bot: true, locked: true, reason: "人工标记为机器人" }, toggleBtn);
      });
    }
  }
  actions.appendChild(toggleBtn);

  if (u.is_bot_locked === true) {
    const unlockBtn = document.createElement("button");
    unlockBtn.type = "button";
    unlockBtn.className = "btn btn-secondary btn-sm";
    unlockBtn.textContent = "恢复自动判定";
    unlockBtn.addEventListener("click", () => {
      sendUpdate(
        {
          is_bot: Boolean(u.is_bot),
          locked: false,
          reason: String(u.is_bot_reason || ""),
        },
        unlockBtn
      );
    });
    actions.appendChild(unlockBtn);
  }

  actions.appendChild(statusMsg);
  bar.appendChild(actions);
  return bar;
}

function syncChatDrawerTabsDom(callsCount = 0) {
  const isCalls = state.chatDrawerTab !== "pipeline";
  if (els.chatDrawerTabCalls) {
    els.chatDrawerTabCalls.textContent = `模型请求 (${callsCount})`;
    els.chatDrawerTabCalls.classList.toggle("active", isCalls);
    els.chatDrawerTabCalls.setAttribute("aria-selected", String(isCalls));
  }
  if (els.chatDrawerTabPipeline) {
    els.chatDrawerTabPipeline.classList.toggle("active", !isCalls);
    els.chatDrawerTabPipeline.setAttribute("aria-selected", String(!isCalls));
  }
}

function switchChatDrawerTab(tab) {
  const next = tab === "pipeline" ? "pipeline" : "calls";
  if (state.chatDrawerTab === next) return;
  state.chatDrawerTab = next;
  if (!state.chatSelectedTraceId) {
    syncChatDrawerTabsDom(0);
    return;
  }
  const summary = state.chatTracesById.get(state.chatSelectedTraceId) || {
    trace_id: state.chatSelectedTraceId,
  };
  const cached = state.chatTracePayloadCache.get(state.chatSelectedTraceId);
  renderChatTraceDrawer(
    cached?.summary || summary,
    cached && !cached.missing ? cached : null
  );
}

async function selectChatTrace(
  traceId,
  { tab = null, callId = null, keepTab = false } = {}
) {
  if (!traceId) return;
  state.chatProfileReqSeq += 1;
  setChatDrawerHeaderMode("trace", "全链路 Trace 透视");
  state.chatSelectedTraceId = traceId;
  if (tab) {
    state.chatDrawerTab = tab;
  } else if (!keepTab) {
    state.chatDrawerTab = "calls";
  }
  state.chatSelectedCallId = callId ?? null;
  if (els.chatTraceDrawer) els.chatTraceDrawer.classList.remove("collapsed");
  if (els.chatResizerRight) els.chatResizerRight.classList.remove("hidden");
  reclampChatColumns();
  renderChatStream();

  const summary = state.chatTracesById.get(traceId) || { trace_id: traceId };
  const cached = state.chatTracePayloadCache.get(traceId);
  if (cached) {
    const rec = cached.missing ? null : cached;
    renderChatTraceDrawer(rec?.summary || summary, rec);
    syncMcModalWithActiveTrace(rec);
    return;
  }

  renderChatTraceDrawer(summary, null, true);
  const replayRunSnapshot = state.chatReplayRunId;
  try {
    const res = await apiFetch(
      withReplayRunIdUrl(`/api/traces/${encodeURIComponent(traceId)}`)
    );
    if (
      state.chatSelectedTraceId !== traceId ||
      state.chatReplayRunId !== replayRunSnapshot
    ) {
      return;
    }
    if (res.status === 401) {
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (res.status === 404 || !res.ok) {
      state.chatTracePayloadCache.set(traceId, { missing: true });
      renderChatTraceDrawer(summary, null);
      syncMcModalWithActiveTrace(null);
      return;
    }
    const payloadRecord = res.data || {};
    state.chatTracePayloadCache.set(traceId, payloadRecord);
    renderChatTraceDrawer(payloadRecord.summary || summary, payloadRecord);
    syncMcModalWithActiveTrace(payloadRecord);
  } catch {
    if (
      state.chatSelectedTraceId === traceId &&
      state.chatReplayRunId === replayRunSnapshot
    ) {
      renderChatTraceDrawer(summary, null);
      syncMcModalWithActiveTrace(null);
    }
  }
}

function createTraceKvGrid(items) {
  const grid = document.createElement("div");
  grid.className = "trace-kv-grid";
  for (const [label, val] of items) {
    const item = document.createElement("div");
    item.className = "trace-kv-item";
    const lbl = document.createElement("span");
    lbl.className = "trace-kv-label";
    lbl.textContent = label;
    const v = document.createElement("span");
    v.className = "trace-kv-val mono";
    v.textContent = val == null || val === "" ? "—" : String(val);
    item.append(lbl, v);
    grid.appendChild(item);
  }
  return grid;
}

function createTraceJsonViewer(title, obj, open = false) {
  const details = document.createElement("details");
  details.className = "trace-json-block";
  if (open) details.open = true;

  const summary = document.createElement("summary");
  summary.className = "trace-json-summary";
  const labelSpan = document.createElement("span");
  labelSpan.textContent = title;
  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "trace-copy-mini";
  copyBtn.textContent = "复制 JSON";
  const formatted =
    typeof obj === "string" ? obj : JSON.stringify(obj ?? null, null, 2);
  copyBtn.addEventListener("click", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    void copyTextToClipboard(formatted, title);
  });
  summary.append(labelSpan, copyBtn);

  const pre = document.createElement("pre");
  pre.className = "trace-pre mono";
  pre.textContent = formatted;
  details.append(summary, pre);
  return details;
}

function createTraceStage(title, badgeText, open, buildBodyFn) {
  const details = document.createElement("details");
  details.className = "trace-stage";
  if (open) details.open = true;

  const summary = document.createElement("summary");
  summary.className = "trace-stage-summary";
  const tSpan = document.createElement("span");
  tSpan.textContent = title;
  summary.appendChild(tSpan);
  if (badgeText) summary.appendChild(makeChatBadge(badgeText));

  const body = document.createElement("div");
  body.className = "trace-stage-body";
  buildBodyFn(body);
  details.append(summary, body);
  return details;
}

function formatMessageContentText(content) {
  if (content == null) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const parts = [];
    let handledAll = content.length > 0;
    for (const item of content) {
      if (typeof item === "string") {
        if (item) parts.push(item);
      } else if (item && typeof item === "object") {
        const t = item.type;
        if (t === "text" && typeof item.text === "string") {
          parts.push(item.text);
        } else if (t === "thinking") {
          const th = typeof item.thinking === "string" ? item.thinking : "";
          parts.push(th ? `[thinking]\n${th}` : "[thinking]");
        } else if (t === "redacted_thinking") {
          parts.push("[redacted_thinking]");
        } else if (t === "tool_use") {
          const inp =
            typeof item.input === "string"
              ? item.input
              : JSON.stringify(item.input ?? {});
          parts.push(`[tool_use ${item.name || "tool"}] ${inp}`);
        } else if (t === "tool_result") {
          const body =
            typeof item.content === "string"
              ? item.content
              : formatMessageContentText(item.content);
          parts.push(`[tool_result ${item.tool_use_id || ""}] ${body}`.trim());
        } else if (t === "image" || t === "image_url") {
          parts.push("[image]");
        } else {
          handledAll = false;
          break;
        }
      } else {
        handledAll = false;
        break;
      }
    }
    if (handledAll) return parts.join("\n\n");
  }
  try {
    return JSON.stringify(content, null, 2);
  } catch {
    return String(content);
  }
}

const DIRECTOR_ACTION_LABELS = {
  reply: { label: "回复 (reply)", cls: "is-reply" },
  wait: { label: "等待 (wait)", cls: "is-wait" },
  ignore: { label: "忽略 (ignore)", cls: "is-ignore" },
};

const DIRECTOR_ADDRESSEE_LABELS = {
  to_self: "找她说话 (to_self)",
  open_to_group: "面向全群 (open_to_group)",
  pair_private: "私下双人聊 (pair_private)",
  to_bot: "对 Bot (to_bot)",
  to_other: "对他人 (to_other)",
  self_mutter: "自言自语 (self_mutter)",
};

const DIRECTOR_INTENT_LABELS = {
  help: "帮忙解答 (help)",
  humor: "玩梗吐槽 (humor)",
  care: "温柔接住 (care)",
  react: "随口接一句 (react)",
  engage: "推进互动 (engage)",
};

const DIRECTOR_TOPIC_OP_LABELS = {
  assign: "归入话题 (assign)",
  promote_new: "晋升新话题 (promote_new)",
  none: "散消息 (none)",
};

const DIRECTOR_REPLY_KIND_LABELS = {
  mentioned: "直接唤醒 (mentioned)",
  continuation: "延续对话 (continuation)",
  initiation: "主动插话 (initiation)",
};

const TRACE_REASON_ZH = {
  filtered_sleep: "睡眠时段静默拦截 (filtered_sleep)",
  bedtime_goodnight: "睡前自然道晚安 (bedtime_goodnight)",
  cancelled_stale: "发送前过时取消 (cancelled_stale)",
  cancelled_stale_deterministic:
    "发送前确定性过时取消 (cancelled_stale_deterministic)",
  cancelled_recalled: "发送前目标消息已撤回取消 (cancelled_recalled)",
  cancelled_low_value: "发前质检拦截（空话/低价值） (cancelled_low_value)",
  cancelled_critic: "发前品控闸拦截 (cancelled_critic)",
  cancelled_group_muted: "群禁言中止 (cancelled_group_muted)",
  speaker_no_reply: "发言阶段主动弃权 [NO_REPLY] (speaker_no_reply)",
  director_mentioned: "直接唤醒/场控回复 (director_mentioned)",
  director_degraded: "场控降级忽略 (director_degraded)",
  director_reply: "场控决定回复 (director_reply)",
  director_wait: "场控决定等待 (director_wait)",
  director_ignore: "场控决定忽略 (director_ignore)",
  filtered_group_muted: "群禁言跳过 (filtered_group_muted)",
  filtered_unanswered_backoff: "连续无人理退避中",
  filtered_proactive_cooldown: "主动起话头冷却中 (filtered_proactive_cooldown)",
  filtered_recent_share: "近期话语份额已满 (filtered_recent_share)",
  filtered_group_silent: "该群已设静默仅回@",
  filtered_at_other: "句首@他人拦截 (filtered_at_other)",
  filtered_at_other_followup: "跟进 @他人 对话拦截 (filtered_at_other_followup)",
  filtered_pair_private: "群友双人私聊拦截 (filtered_pair_private)",
  filtered_bot_loop: "外部机器人防乒乓死循环拦截 (filtered_bot_loop)",
  filtered_external_bot_cooldown:
    "外部机器人冷插话冷却中 (filtered_external_bot_cooldown)",
  filtered_external_bot_target:
    "目标为外部机器人拦截 (filtered_external_bot_target)",
  filtered_external_bot_replied:
    "外部机器人已回复该消息拦截 (filtered_external_bot_replied)",
  filtered_dropped_target:
    "同目标近期已弃权/拦截跳过 (filtered_dropped_target)",
  filtered_drop_backoff:
    "主动插话连续弃权/拦截退避中 (filtered_drop_backoff)",
  skipped_low_signal: "低信号直跳 (skipped_low_signal)",
};

function formatTraceReasonZh(reason) {
  const key = String(reason || "").trim();
  return TRACE_REASON_ZH[key] || key || "";
}

function renderDirectorTraceBlock(dir) {
  const box = document.createElement("div");
  box.className = "trace-director-box";
  const dec = dir.decision && typeof dir.decision === "object" ? dir.decision : {};
  const actionKey = String(dec.action || "ignore").trim().toLowerCase();
  const actMeta = DIRECTOR_ACTION_LABELS[actionKey] || {
    label: actionKey || "unknown",
    cls: "is-ignore",
  };

  const head = document.createElement("div");
  head.className = "trace-director-head";
  const actBadge = document.createElement("span");
  actBadge.className = `trace-action-badge ${actMeta.cls}`;
  actBadge.textContent = `场控动作：${actMeta.label}`;
  head.appendChild(actBadge);

  const quoteBadge = makeChatBadge(
    dec.should_quote ? "引用回复 (should_quote: 是)" : "直接发送 (should_quote: 否)",
    dec.should_quote ? "is-source" : ""
  );
  head.appendChild(quoteBadge);
  if (dec.effort) {
    head.appendChild(makeChatBadge(`effort: ${dec.effort}`));
  }
  if (dir.degraded) {
    head.appendChild(makeChatBadge("降级 Fail-Closed", "is-dryrun"));
  }
  if (dir.target_is_bot === true) {
    head.appendChild(makeChatBadge("目标：外部机器人", "bot-identity-badge"));
  }
  box.appendChild(head);

  const updates = Array.isArray(dir.message_updates) ? dir.message_updates : [];
  const primaryUpdate =
    updates.find(
      (u) => dec.target_msg_id != null && u?.msg_id === dec.target_msg_id
    ) ||
    updates[0] ||
    null;
  const rawAddr = dec.addressee || primaryUpdate?.addressee || "";
  const addresseeVal = rawAddr
    ? DIRECTOR_ADDRESSEE_LABELS[rawAddr] || String(rawAddr)
    : "—";
  const completenessVal = primaryUpdate?.completeness
    ? primaryUpdate.completeness === "complete"
      ? "完整 (complete)"
      : "未说完 (incomplete)"
    : "—";

  const kvItems = [
    ["场控模型", dir.model || "—"],
    ["场控耗时", formatLatencyShort(dir.latency_ms)],
    ["社交指向 (addressee)", addresseeVal],
  ];
  const showCompleteness =
    primaryUpdate?.completeness === "incomplete" ||
    (dec.reply_brief == null &&
      dec.addressee == null &&
      Boolean(primaryUpdate?.completeness));
  if (showCompleteness) {
    kvItems.push(["语意完整度", completenessVal]);
  }
  kvItems.push(
    ["目标消息 (target_msg_id)", dec.target_msg_id ?? "—"],
    ["引用回复 (should_quote)", dec.should_quote ? "是" : "否"]
  );
  const personaFit = dec.persona_fit ?? dir.persona_fit;
  const knowledgeFit = dec.knowledge_fit ?? dir.knowledge_fit;
  if (personaFit !== undefined && personaFit !== null) {
    kvItems.push(["人设契合 (persona_fit)", String(personaFit)]);
  }
  if (knowledgeFit !== undefined && knowledgeFit !== null) {
    kvItems.push(["知识契合 (knowledge_fit)", String(knowledgeFit)]);
  }
  if (dir.reply_kind) {
    const rk = String(dir.reply_kind).trim();
    kvItems.push(["回复类型 (reply_kind)", DIRECTOR_REPLY_KIND_LABELS[rk] || rk]);
  }
  if (dir.target_is_bot === true) {
    kvItems.push(["目标发送者", "外部机器人 (target_is_bot)"]);
  }
  if (dir.reply_to_is_bot === true) {
    kvItems.push(["引用外部机器人", "是"]);
  }
  if (Array.isArray(dir.active_other_bots) && dir.active_other_bots.length > 0) {
    kvItems.push([
      "窗口活跃外部机器人",
      dir.active_other_bots.map((x) => String(x)).join(", "),
    ]);
  }
  if (dir.continues_at_other) {
    const gap = dir.continues_at_other_gap_sec;
    const gapStr =
      typeof gap === "number" && Number.isFinite(gap)
        ? `（${Math.round(gap)}s 后）`
        : "";
    kvItems.push(["跟进 @他人", `${String(dir.continues_at_other)}${gapStr}`]);
  }
  if (dir.addressee_overridden_from_to_self === true) {
    kvItems.push(["指向纠偏", "已从 to_self 降级"]);
  }
  if (dir.mentions_bot_name === true) {
    kvItems.push(["点名命中自己", "是 (mentions_bot_name)"]);
  }
  if (
    Array.isArray(dir.mentioned_other_names) &&
    dir.mentioned_other_names.length > 0
  ) {
    kvItems.push([
      "点名提及他人",
      dir.mentioned_other_names.map((x) => String(x)).join(", "),
    ]);
  }
  if (dir.would_backoff === true) {
    kvItems.push(["演练退避模拟", "会触发无人理退避"]);
  }
  kvItems.push(["决策理由 (reason)", dec.reason || "—"]);
  box.appendChild(createTraceKvGrid(kvItems));

  const brief =
    dec.reply_brief && typeof dec.reply_brief === "object" ? dec.reply_brief : null;
  const briefDir = brief ? String(brief.direction || "").trim() : "";
  const briefAvoid = brief ? String(brief.avoid || "").trim() : "";
  const briefIntent = brief ? String(brief.intent || "").trim().toLowerCase() : "";
  const aspects = Array.isArray(dec.reply_aspects) ? dec.reply_aspects : [];
  if (brief && (briefDir || briefAvoid || briefIntent)) {
    const sub = document.createElement("div");
    sub.className = "trace-sub-label";
    sub.textContent = "回复交接单（reply_brief）";
    const briefItems = [];
    if (briefIntent) {
      briefItems.push([
        "意图",
        DIRECTOR_INTENT_LABELS[briefIntent] || briefIntent,
      ]);
    }
    if (briefDir) briefItems.push(["回复方向", briefDir]);
    if (briefAvoid) briefItems.push(["避雷", briefAvoid]);
    box.append(sub, createTraceKvGrid(briefItems));
  } else if (aspects.length > 0) {
    const sub = document.createElement("div");
    sub.className = "trace-sub-label";
    sub.textContent = `应该回复哪些方面（reply_aspects · ${aspects.length}）`;
    const ul = document.createElement("ul");
    ul.className = "trace-aspects-list";
    for (const asp of aspects) {
      const li = document.createElement("li");
      li.textContent = String(asp);
      ul.appendChild(li);
    }
    box.append(sub, ul);
  }

  const crud = dir.topic_crud && typeof dir.topic_crud === "object" ? dir.topic_crud : null;
  if (updates.length > 0 || crud) {
    const sub = document.createElement("div");
    sub.className = "trace-sub-label";
    sub.textContent = "话题 CRUD 动作";
    const ul = document.createElement("ul");
    ul.className = "trace-crud-list";
    for (const u of updates) {
      if (!u || typeof u !== "object") continue;
      const opLabel = DIRECTOR_TOPIC_OP_LABELS[u.topic_op] || String(u.topic_op || "none");
      const parts = [`msg #${u.msg_id ?? "?"}`, opLabel];
      if (u.topic_id != null) parts.push(`topic #${u.topic_id}`);
      if (u.title) parts.push(`「${u.title}」`);
      if (u.addressee) {
        parts.push(DIRECTOR_ADDRESSEE_LABELS[u.addressee] || u.addressee);
      }
      const li = document.createElement("li");
      li.textContent = parts.join(" · ");
      ul.appendChild(li);
    }
    if (crud) {
      const promoted = Array.isArray(crud.promoted_topic_ids)
        ? crud.promoted_topic_ids
        : [];
      const archived = Array.isArray(crud.archived_topic_ids)
        ? crud.archived_topic_ids
        : [];
      const assigned = Array.isArray(crud.assigned_msg_ids)
        ? crud.assigned_msg_ids
        : [];
      const summaryParts = [`已归属消息 ${assigned.length} 条`];
      if (promoted.length > 0) {
        summaryParts.push(`新建话题 #${promoted.join(", #")}`);
      }
      if (archived.length > 0) {
        summaryParts.push(`自动归档话题 #${archived.join(", #")}`);
      }
      if (crud.ignored_updates > 0) {
        summaryParts.push(`忽略无效指令 ${crud.ignored_updates} 条`);
      }
      const li = document.createElement("li");
      li.textContent = `执行结果：${summaryParts.join(" · ")}`;
      ul.appendChild(li);
    }
    box.append(sub, ul);
  }

  if (dir.error) {
    const errBox = document.createElement("div");
    errBox.className = "trace-error-box";
    errBox.textContent = `场控错误：${dir.error}`;
    box.appendChild(errBox);
  }

  box.appendChild(createTraceJsonViewer("director（完整场控载荷）", dir));
  return box;
}

/* ---------- PR #60: Model Call Inspector, Waterfall, Widescreen Modal & Global Page ---------- */

function mkMcEl(tag, cls = "", text = "") {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== "") el.textContent = text;
  return el;
}

function getModelCallSceneMeta(scene, roleLabel = "") {
  const key = String(scene || "").trim().toLowerCase();
  const label =
    USAGE_SCENE_LABELS[key] ||
    (roleLabel && USAGE_SCENE_LABELS[String(roleLabel).trim().toLowerCase()]) ||
    (roleLabel && String(roleLabel).trim()) ||
    key ||
    "未知场景";
  if (
    key.startsWith("vision") ||
    key === "sticker_ai_edit_vision" ||
    key === "sticker_agent_vision"
  ) {
    return { icon: "👁", label, cls: "mc-scene-vision" };
  }
  if (key === "sticker_agent" || key === "sticker_ai_edit") {
    return { icon: "✨", label, cls: "mc-scene-other" };
  }
  if (key === "director" || key === "critic_gate") {
    return { icon: "🎬", label, cls: "mc-scene-director" };
  }
  if (
    key === "chat_reply" ||
    key === "proactive" ||
    key === "owner_notify" ||
    key === "bedtime_goodnight"
  ) {
    return { icon: "💬", label, cls: "mc-scene-chat" };
  }
  if (key === "preset_test") return { icon: "🧪", label, cls: "mc-scene-other" };
  if (key.startsWith("jev")) return { icon: "🧭", label, cls: "mc-scene-jev" };
  if (key.startsWith("embedding")) return { icon: "🧲", label, cls: "mc-scene-embed" };
  if (key.includes("memory") || key.includes("profile") || key.includes("consolidate")) {
    return { icon: "🧠", label, cls: "mc-scene-memory" };
  }
  if (key.startsWith("diary") || key === "signature") return { icon: "📝", label, cls: "mc-scene-diary" };
  return { icon: "⚡", label, cls: "mc-scene-other" };
}

function formatModelCallStatus(call) {
  const status = String(call?.status || "ok").toLowerCase();
  if (status === "ok") return { label: "OK", short: "OK", cls: "is-ok", isError: false };
  if (status === "timeout") return { label: "超时", short: "⏱", cls: "is-error", isError: true };
  if (call?.http_status) {
    return { label: `HTTP ${call.http_status}`, short: `✗ ${call.http_status}`, cls: "is-error", isError: true };
  }
  return { label: String(call?.error_code || status || "异常"), short: "✗", cls: "is-error", isError: true };
}

function formatModelCallTokensSummary(call) {
  const inp = Number(call?.input_tokens) || 0;
  const cached = Number(call?.cached_tokens) || 0;
  const cacheCreation = Number(call?.cache_creation_tokens) || 0;
  const out = Number(call?.output_tokens) || 0;
  const reas = Number(call?.reasoning_tokens) || 0;
  const hitPct = inp > 0 ? `${Math.round((cached / inp) * 100)}%` : "0%";
  let base = `入 ${formatCompactNumber(inp)} (${hitPct})`;
  if (cacheCreation > 0) {
    base += ` · 写缓 ${formatCompactNumber(cacheCreation)}`;
  }
  base += ` · 出 ${formatCompactNumber(out)}`;
  return reas > 0 ? `${base} · 思 ${formatCompactNumber(reas)}` : base;
}

function makeCopyFeedbackBtn(label, getTextFn, toastLabel) {
  const btn = mkMcEl("button", "trace-copy-mini", label);
  btn.type = "button";
  btn.addEventListener("click", async (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    await copyTextToClipboard(getTextFn(), toastLabel || label);
    btn.textContent = "✓ 已复制";
    window.setTimeout(() => {
      if (btn.textContent === "✓ 已复制") btn.textContent = label;
    }, 1500);
  });
  return btn;
}

function tryPrettyJsonString(text) {
  const t = String(text || "").trim();
  if (!((t.startsWith("{") && t.endsWith("}")) || (t.startsWith("[") && t.endsWith("]")))) return null;
  try {
    return JSON.stringify(JSON.parse(t), null, 2);
  } catch {
    return null;
  }
}

function renderModelCallInspector(call, { wide = false } = {}) {
  const wrap = mkMcEl("div", "mc-inspector");
  if (!call) {
    wrap.appendChild(mkMcEl("div", "loading-state", "请选择一条模型调用记录。"));
    return wrap;
  }
  const reqObj = call.request ?? null;
  const resObj = call.response ?? null;
  const stMeta = formatModelCallStatus(call);

  const inPane = mkMcEl("div", "mc-pane");
  const inHead = mkMcEl("div", "mc-pane-head");
  inHead.append(
    mkMcEl("span", "mc-pane-title", "📥 Input（输入）"),
    makeCopyFeedbackBtn("复制 Request JSON", () => JSON.stringify(reqObj ?? null, null, 2), "Request JSON")
  );
  inPane.appendChild(inHead);

  if (reqObj && Array.isArray(reqObj.messages)) {
    const list = mkMcEl("div", "mc-msg-list");
    const hasTopLevelSystem =
      reqObj.system != null &&
      ((typeof reqObj.system === "string" && reqObj.system.trim().length > 0) ||
        (Array.isArray(reqObj.system) && reqObj.system.length > 0));
    const displayMessages = hasTopLevelSystem
      ? [{ role: "system", content: reqObj.system }, ...reqObj.messages]
      : reqObj.messages;
    const hasNonDatetimeReminder = (text) => {
      if (!text) return false;
      const matches = text.match(/<system[-_]reminder>[\s\S]*?<\/system[-_]reminder>/gi);
      if (!matches) {
        return /<system[-_]reminder>/i.test(text);
      }
      return matches.some((block) => {
        const inner = block
          .replace(/^<system[-_]reminder>\s*/i, "")
          .replace(/\s*<\/system[-_]reminder>$/i, "")
          .trim();
        return !/^Current datetime:[^\n]*$/i.test(inner);
      });
    };
    const buildMcMsgCard = (m, idx) => {
      const role = String(m?.role || "unknown");
      const text = formatMessageContentText(m?.content);
      const hasReminder = hasNonDatetimeReminder(text);
      const collapseDefault = role === "system" && text.length > 400 && !hasReminder;
      const firstLine = text.split(/\r?\n/).map((s) => s.trim()).find(Boolean) || "(empty)";
      const preview = firstLine.length > 76 ? `${firstLine.slice(0, 76)}…` : firstLine;
      const card = mkMcEl("details", `mc-msg-card${hasReminder ? " mc-has-reminder" : ""}`);
      if (!collapseDefault) card.open = true;
      const head = mkMcEl("summary", "mc-msg-head");
      head.append(
        mkMcEl("span", `trace-role-badge role-${role}`, role),
        mkMcEl("span", "mono", `#${idx + 1} · ${text.length} 字`)
      );
      if (hasReminder) head.appendChild(makeChatBadge("<system-reminder>", "is-dryrun"));
      if (collapseDefault) head.appendChild(mkMcEl("span", "mc-msg-preview", preview));
      card.append(head, mkMcEl("pre", "mc-msg-body mono", text || "(empty)"));
      return card;
    };

    displayMessages.forEach((m, idx) => {
      list.appendChild(buildMcMsgCard(m, idx));
    });
    inPane.appendChild(list);
    if (Array.isArray(reqObj.tools) && reqObj.tools.length > 0) {
      inPane.appendChild(mkMcEl("div", "trace-sub-label", `声明工具（${reqObj.tools.length}）`));
      const chips = mkMcEl("div", "trace-chip-list");
      for (const t of reqObj.tools) {
        chips.appendChild(mkMcEl("span", "trace-chip mono", String(t?.function?.name || t?.name || "tool")));
      }
      inPane.appendChild(chips);
    }
  } else {
    inPane.appendChild(mkMcEl("pre", "mc-msg-body mono", JSON.stringify(reqObj ?? null, null, 2)));
  }

  const outPane = mkMcEl("div", "mc-pane");
  const outHead = mkMcEl("div", "mc-pane-head");
  outHead.append(
    mkMcEl("span", "mc-pane-title", "📤 Output（输出）"),
    makeCopyFeedbackBtn("复制 Response JSON", () => JSON.stringify(resObj ?? null, null, 2), "Response JSON")
  );
  outPane.appendChild(outHead);

  if (stMeta.isError || call.error_body) {
    const errBox = mkMcEl("div", "mc-error-banner");
    const parts = [`状态：${stMeta.label}`];
    if (call.http_status) parts.push(`HTTP ${call.http_status}`);
    if (call.error_code) parts.push(`错误码：${call.error_code}`);
    errBox.appendChild(mkMcEl("div", "mono", parts.join(" · ")));
    if (call.error_body) errBox.appendChild(mkMcEl("pre", "mc-error-pre mono", String(call.error_body)));
    outPane.appendChild(errBox);
  }

  if (call.reasoning_content) {
    const rDetails = mkMcEl("details", "trace-json-block");
    const rTok = Number(call.reasoning_tokens) || 0;
    const rSum = mkMcEl("summary", "trace-json-summary");
    rSum.appendChild(
      mkMcEl("span", "", `思考过程 (Reasoning) · ${call.reasoning_content.length} 字${rTok > 0 ? ` · ${rTok} tok` : ""}`)
    );
    rDetails.append(rSum, mkMcEl("pre", "mc-msg-body mono", String(call.reasoning_content)));
    outPane.appendChild(rDetails);
  }

  const rawOut =
    call.output_text ||
    (typeof resObj?.choices?.[0]?.message?.content === "string"
      ? resObj.choices[0].message.content
      : Array.isArray(resObj?.content)
        ? resObj.content
            .filter((b) => b && b.type === "text" && typeof b.text === "string")
            .map((b) => b.text)
            .join("")
        : "");
  if (rawOut) {
    outPane.append(
      mkMcEl("div", "trace-sub-label", "模型输出 (Content)"),
      mkMcEl("pre", "mc-msg-body mono", tryPrettyJsonString(rawOut) || String(rawOut))
    );
  } else if (!stMeta.isError && !(Array.isArray(call.tool_calls) && call.tool_calls.length)) {
    outPane.appendChild(mkMcEl("div", "trace-sub-label", "（无文本正文输出，见下方原始 Response JSON）"));
  }

  if (Array.isArray(call.tool_calls) && call.tool_calls.length > 0) {
    outPane.appendChild(mkMcEl("div", "trace-sub-label", `工具调用 (tool_calls · ${call.tool_calls.length})`));
    for (const tc of call.tool_calls) {
      const card = mkMcEl("div", "mc-tool-card");
      const rawArgs = tc?.function?.arguments ?? tc?.arguments ?? "";
      const prettyArgs =
        typeof rawArgs === "string" ? tryPrettyJsonString(rawArgs) || rawArgs : JSON.stringify(rawArgs, null, 2);
      card.append(
        mkMcEl("div", "mono", String(tc?.function?.name || tc?.name || "unknown_tool")),
        mkMcEl("pre", "trace-pre mono", prettyArgs || "{}")
      );
      outPane.appendChild(card);
    }
  }
  outPane.appendChild(createTraceJsonViewer("原始 Response JSON", resObj, false));

  const paramsPane = mkMcEl("div", "mc-pane");
  paramsPane.appendChild(mkMcEl("div", "mc-pane-title", "⚙️ Params & Usage"));
  const inp = Number(call.input_tokens) || 0;
  const cached = Number(call.cached_tokens) || 0;
  const cacheCreation = Number(call.cache_creation_tokens) || 0;
  const hitPct = inp > 0 ? `${((cached / inp) * 100).toFixed(1)}%` : "0.0%";
  const rf = reqObj?.response_format;
  const rfText = rf && typeof rf === "object" ? rf.type || JSON.stringify(rf) : rf != null ? String(rf) : "—";
  paramsPane.appendChild(
    createTraceKvGrid([
      ["Endpoint", [call.provider_host, call.endpoint_path].filter(Boolean).join("") || "—"],
      ["Model / Protocol", `${call.model || "—"} (${call.protocol ? formatEnumLabel(call.protocol) : "—"})`],
      ["Temperature / MaxTokens", `${reqObj?.temperature ?? "—"} / ${reqObj?.max_tokens ?? reqObj?.max_completion_tokens ?? "—"}`],
      [
        "ReasoningEffort / Format",
        `${
          reqObj?.reasoning_effort ??
          reqObj?.reasoning?.effort ??
          (reqObj?.thinking && typeof reqObj.thinking === "object"
            ? reqObj.thinking.type === "enabled"
              ? `thinking:enabled(${reqObj.thinking.budget_tokens ?? ""})`
              : `thinking:${reqObj.thinking.type || "unknown"}`
            : "—")
        } / ${rfText}`,
      ],
      ["输入 / 缓存命中 / 写入", `${inp} / ${cached} (${hitPct}) / ${cacheCreation}`],
      ["输出 / 思考 / 耗时", `${call.output_tokens ?? 0} / ${call.reasoning_tokens ?? 0} / ${formatLatencyShort(call.latency_ms) || "0ms"}`],
    ])
  );

  if (wide) {
    const grid = mkMcEl("div", "mc-inspector-wide-grid");
    grid.append(inPane, outPane);
    wrap.append(paramsPane, grid);
  } else {
    wrap.append(inPane, outPane, paramsPane);
  }
  return wrap;
}

function renderModelCallWaterfall(calls, selectedId, onSelect) {
  const frag = document.createDocumentFragment();
  let totLat = 0, totIn = 0, totCached = 0, totCacheCreation = 0, totOut = 0, totReas = 0, errCnt = 0;
  let minStart = Infinity, maxEnd = -Infinity;
  for (const c of calls) {
    const lat = Math.max(0, Number(c.latency_ms) || 0);
    totLat += lat;
    totIn += Number(c.input_tokens) || 0;
    totCached += Number(c.cached_tokens) || 0;
    totCacheCreation += Number(c.cache_creation_tokens) || 0;
    totOut += Number(c.output_tokens) || 0;
    totReas += Number(c.reasoning_tokens) || 0;
    if (String(c.status || "ok").toLowerCase() !== "ok") errCnt += 1;
    const st = Number(c.started_at);
    if (Number.isFinite(st) && st > 0) {
      minStart = Math.min(minStart, st);
      maxEnd = Math.max(maxEnd, st + lat / 1000);
    }
  }
  const hitPct = totIn > 0 ? `${Math.round((totCached / totIn) * 100)}%` : "0%";
  const spanSec = Number.isFinite(minStart) && Number.isFinite(maxEnd) && maxEnd > minStart ? maxEnd - minStart : 0;

  const summaryBar = mkMcEl("div", "mc-summary-bar mono");
  summaryBar.append(
    makeChatBadge(`共 ${calls.length} 次调用`),
    makeChatBadge(`累计耗时 ${formatLatencyShort(totLat) || "0ms"}`),
    makeChatBadge(
      `入 ${formatCompactNumber(totIn)} (缓存 ${hitPct})${totCacheCreation > 0 ? ` · 写缓 ${formatCompactNumber(totCacheCreation)}` : ""} · 出 ${formatCompactNumber(totOut)}${totReas > 0 ? ` · 思 ${formatCompactNumber(totReas)}` : ""}`
    )
  );
  if (errCnt > 0) summaryBar.appendChild(mkMcEl("span", "mc-status-badge is-error", `异常 ${errCnt}`));
  frag.appendChild(summaryBar);

  const list = mkMcEl("div", "mc-waterfall-list");
  calls.forEach((c, idx) => {
    const scMeta = getModelCallSceneMeta(c.scene, c.role_label);
    const stMeta = formatModelCallStatus(c);
    const lat = Math.max(0, Number(c.latency_ms) || 0);
    let leftPct = 0, widthPct = 100;
    if (spanSec > 0 && Number.isFinite(Number(c.started_at))) {
      leftPct = Math.max(0, Math.min(96, ((Number(c.started_at) - minStart) / spanSec) * 100));
      widthPct = Math.max(4, Math.min(100 - leftPct, (lat / 1000 / spanSec) * 100));
    } else if (totLat > 0) {
      widthPct = Math.max(4, Math.min(100, (lat / totLat) * 100));
    }
    const btn = mkMcEl("button", `mc-wf-row${c.id === selectedId ? " is-selected" : ""}${stMeta.isError ? " is-error" : ""}`);
    btn.type = "button";
    const top = mkMcEl("div", "mc-wf-top");
    const mdl = mkMcEl("span", "mc-wf-model mono", c.model || "—");
    mdl.title = c.model || "";
    top.append(
      mkMcEl("span", "mono", `#${idx + 1}`),
      mkMcEl("span", `mc-wf-scene ${scMeta.cls}`, `${scMeta.icon} ${scMeta.label}`),
      mdl,
      mkMcEl("span", `mc-status-badge ${stMeta.cls}`, stMeta.label)
    );
    const track = mkMcEl("div", "mc-wf-track");
    const bar = mkMcEl("div", `mc-wf-bar${stMeta.isError ? " is-error" : ""}`);
    bar.style.left = `${leftPct.toFixed(1)}%`;
    bar.style.width = `${widthPct.toFixed(1)}%`;
    track.appendChild(bar);
    const meta = mkMcEl("div", "mc-wf-meta mono");
    meta.append(mkMcEl("span", "", formatLatencyShort(lat) || "0ms"), mkMcEl("span", "", formatModelCallTokensSummary(c)));
    btn.append(top, track, meta);
    btn.addEventListener("click", () => onSelect(c.id));
    list.appendChild(btn);
  });
  frag.appendChild(list);
  return frag;
}

function closeMcModal() {
  state.mcModalOpen = false;
  state.mcModalSource = "";
  state.mcModalCalls = [];
  state.mcModalActiveId = null;
  state.mcModalLoading = false;
  if (els.mcModal) els.mcModal.classList.add("hidden");
}

function renderMcModal() {
  if (!els.mcModal || !els.mcModalList || !els.mcModalDetail) return;
  els.mcModal.classList.toggle("hidden", !state.mcModalOpen);
  if (!state.mcModalOpen) return;
  if (els.mcModalTitle) els.mcModalTitle.textContent = state.mcModalTitle || "模型调用透视";
  const activeCall = state.mcModalCalls.find((c) => c.id === state.mcModalActiveId) || state.mcModalCalls[0] || null;
  if (activeCall) state.mcModalActiveId = activeCall.id;

  if (els.mcModalMeta) {
    els.mcModalMeta.textContent = "";
    if (activeCall?.trace_id) els.mcModalMeta.appendChild(makeChatBadge(`Trace: ${activeCall.trace_id}`));
    if (activeCall?.session_key) els.mcModalMeta.appendChild(makeChatBadge(activeCall.session_key, "is-source"));
    if (activeCall) {
      const stMeta = formatModelCallStatus(activeCall);
      els.mcModalMeta.appendChild(mkMcEl("span", `mc-status-badge ${stMeta.cls}`, stMeta.label));
    }
  }
  els.mcModalList.textContent = "";
  if (!state.mcModalCalls.length) {
    els.mcModalList.appendChild(mkMcEl("div", "loading-state", state.mcModalLoading ? "加载中..." : "暂无调用记录"));
  } else {
    state.mcModalCalls.forEach((c, idx) => {
      const scMeta = getModelCallSceneMeta(c.scene, c.role_label);
      const stMeta = formatModelCallStatus(c);
      const item = mkMcEl("button", `mc-wf-row${c.id === state.mcModalActiveId ? " is-selected" : ""}${stMeta.isError ? " is-error" : ""}`);
      item.type = "button";
      const top = mkMcEl("div", "mc-wf-top");
      top.append(
        mkMcEl("span", "mc-wf-scene", `#${idx + 1} ${scMeta.icon} ${scMeta.label}`),
        mkMcEl("span", `mc-status-badge ${stMeta.cls}`, stMeta.label)
      );
      item.append(top, mkMcEl("div", "mc-wf-meta mono", `${c.model || "—"} · ${formatLatencyShort(c.latency_ms) || "0ms"}`));
      item.addEventListener("click", () => {
        state.mcModalActiveId = c.id;
        if (state.mcModalSource === "trace") state.chatSelectedCallId = c.id;
        renderMcModal();
      });
      els.mcModalList.appendChild(item);
    });
  }
  els.mcModalDetail.textContent = "";
  els.mcModalDetail.appendChild(
    state.mcModalLoading
      ? mkMcEl("div", "loading-state", "正在加载完整模型调用载荷...")
      : renderModelCallInspector(activeCall, { wide: true })
  );
}

function openTraceExpandModal() {
  const cached = state.chatTracePayloadCache.get(state.chatSelectedTraceId);
  const calls = Array.isArray(cached?.model_calls) ? cached.model_calls : [];
  if (!calls.length) return;
  state.mcModalOpen = true;
  state.mcModalSource = "trace";
  state.mcModalCalls = calls;
  state.mcModalActiveId = state.chatSelectedCallId || calls[0].id;
  state.mcModalTitle = `Trace 模型请求透视 (${calls.length})`;
  state.mcModalLoading = false;
  renderMcModal();
}

function syncMcModalWithActiveTrace(payloadRecord) {
  if (!state.mcModalOpen || state.mcModalSource !== "trace") return;
  const calls = Array.isArray(payloadRecord?.model_calls) ? payloadRecord.model_calls : [];
  state.mcModalCalls = calls;
  state.mcModalActiveId = calls[0]?.id ?? null;
  state.mcModalTitle = `Trace 模型请求透视 (${calls.length})`;
  state.mcModalLoading = false;
  renderMcModal();
}

async function openModelCallDetailModal(callId, { title = "", runId = "" } = {}) {
  if (!callId) return;
  const reqSeq = ++state.mcModalReqSeq;
  state.mcModalOpen = true;
  state.mcModalSource = "detail";
  state.mcModalCalls = [];
  state.mcModalActiveId = callId;
  state.mcModalTitle = title || `模型调用 #${callId}`;
  state.mcModalLoading = true;
  renderMcModal();
  try {
    const baseDetailUrl = `/api/model-calls/${encodeURIComponent(callId)}`;
    const detailUrl = runId
      ? `${baseDetailUrl}?run_id=${encodeURIComponent(runId)}`
      : state.activePage === "chats"
        ? withReplayRunIdUrl(baseDetailUrl)
        : baseDetailUrl;
    const res = await apiFetch(detailUrl);
    if (reqSeq !== state.mcModalReqSeq || !state.mcModalOpen) return;
    if (res.status === 401) {
      closeMcModal();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok || !res.data) {
      state.mcModalLoading = false;
      renderMcModal();
      showToast(res.data?.detail || "加载模型调用详情失败。", "danger");
      return;
    }
    const detail = res.data;
    const scMeta = getModelCallSceneMeta(detail.scene, detail.role_label);
    state.mcModalCalls = [detail];
    state.mcModalActiveId = detail.id;
    state.mcModalTitle = `${scMeta.icon} ${scMeta.label} · #${detail.id}`;
    state.mcModalLoading = false;
    renderMcModal();
  } catch (err) {
    if (reqSeq === state.mcModalReqSeq) {
      state.mcModalLoading = false;
      renderMcModal();
      showToast(`加载模型调用详情失败：${err instanceof Error ? err.message : String(err)}`, "danger");
    }
  }
}

function syncChatCallFilterChipsDom() {
  if (!els.chatCallFilterChips) return;
  for (const btn of els.chatCallFilterChips.querySelectorAll("[data-chat-call-filter]")) {
    const active = btn.getAttribute("data-chat-call-filter") === state.chatCallFilter;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
}

function switchChatSubview(subview) {
  const next = subview === "bg" ? "bg" : "stream";
  state.chatSubview = next;
  if (els.chatSubviewTabs) {
    for (const btn of els.chatSubviewTabs.querySelectorAll("[data-chat-subview]")) {
      const active = btn.getAttribute("data-chat-subview") === next;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
  }
  const isBg = next === "bg";
  if (els.chatStreamFilters) els.chatStreamFilters.classList.toggle("hidden", isBg);
  if (els.chatTopicBar) els.chatTopicBar.classList.toggle("hidden", isBg || state.chatTopicsMap.size === 0);
  if (els.chatStreamScroll) els.chatStreamScroll.classList.toggle("hidden", isBg);
  if (els.chatNewMsgPill && isBg) els.chatNewMsgPill.classList.add("hidden");
  if (els.chatBgCallsPane) els.chatBgCallsPane.classList.toggle("hidden", !isBg);
  if (isBg) void loadChatBgCalls();
}

function renderChatBgCalls() {
  if (!els.chatBgCallsList) return;
  els.chatBgCallsList.textContent = "";
  if (els.chatBgCallsSummary) {
    els.chatBgCallsSummary.textContent = state.chatActiveSessionKey
      ? `${state.chatActiveSessionKey} · 后台调用 ${state.chatBgCalls.length} 条`
      : "未选择会话";
  }
  if (!state.chatActiveSessionKey || state.chatBgLoading || !state.chatBgCalls.length) {
    const msg = !state.chatActiveSessionKey
      ? "请先在左侧选择一个会话。"
      : state.chatBgLoading
        ? "正在加载本会话后台异步模型调用..."
        : "当前会话暂无后台异步模型调用记录。";
    els.chatBgCallsList.appendChild(mkMcEl("div", "loading-state", msg));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const c of state.chatBgCalls) {
    const scMeta = getModelCallSceneMeta(c.scene, c.role_label);
    const stMeta = formatModelCallStatus(c);
    const row = mkMcEl("button", "mc-bg-row");
    row.type = "button";
    const top = mkMcEl("div", "mc-bg-row-top");
    top.append(
      mkMcEl("span", `mc-wf-scene ${scMeta.cls}`, `${scMeta.icon} ${scMeta.label}`),
      mkMcEl("span", `mc-status-badge ${stMeta.cls}`, stMeta.label),
      mkMcEl("span", "mono", c.model || "—"),
      mkMcEl("span", "mono", formatChatTime(c.started_at, false))
    );
    row.append(
      top,
      mkMcEl("div", "mc-bg-row-sub mono", `${c.provider_host || "—"} · ${formatLatencyShort(c.latency_ms) || "0ms"} · ${formatModelCallTokensSummary(c)}`)
    );
    row.addEventListener("click", () => { void openModelCallDetailModal(c.id); });
    frag.appendChild(row);
  }
  els.chatBgCallsList.appendChild(frag);
}

async function loadChatBgCalls() {
  const sk = state.chatActiveSessionKey;
  if (!sk) { state.chatBgCalls = []; renderChatBgCalls(); return; }
  const reqSeq = ++state.chatBgReqSeq;
  state.chatBgLoading = true;
  renderChatBgCalls();
  try {
    const params = new URLSearchParams({ session_key: sk, background_only: "1", limit: "50" });
    appendReplayRunIdParam(params);
    const res = await apiFetch(`/api/model-calls?${params.toString()}`);
    if (reqSeq !== state.chatBgReqSeq || state.chatActiveSessionKey !== sk) return;
    if (res.status === 401) { stopAllPolling(); openAuthModal("访问令牌无效或已过期，请重新验证。"); return; }
    state.chatBgCalls = res.ok && Array.isArray(res.data?.calls) ? res.data.calls : [];
    if (!res.ok) showToast(res.data?.detail || "加载后台模型调用失败。", "danger");
  } catch (err) {
    if (reqSeq !== state.chatBgReqSeq || state.chatActiveSessionKey !== sk) return;
    showToast(`加载后台模型调用失败：${err instanceof Error ? err.message : String(err)}`, "danger");
  } finally {
    if (reqSeq === state.chatBgReqSeq && state.chatActiveSessionKey === sk) {
      state.chatBgLoading = false;
      renderChatBgCalls();
    }
  }
}

function stepChatTraceByKey(delta) {
  const ordered = [];
  const seen = new Set();
  for (const m of getFilteredChatMessages()) {
    for (const tid of state.chatTracesByMsgId.get(String(m.id)) || []) {
      if (tid && state.chatTracesById.has(tid) && !seen.has(tid)) { seen.add(tid); ordered.push(tid); }
    }
  }
  if (!ordered.length) return false;
  const curIdx = ordered.indexOf(state.chatSelectedTraceId);
  const nextIdx = curIdx === -1 ? (delta < 0 ? ordered.length - 1 : 0) : Math.max(0, Math.min(ordered.length - 1, curIdx + delta));
  const nextTid = ordered[nextIdx];
  if (!nextTid) return false;
  void selectChatTrace(nextTid, { keepTab: true });
  const firstMid = getLinkedMsgIdSet(nextTid).values().next().value;
  if (firstMid != null && els.chatMessagesStream) {
    els.chatMessagesStream.querySelector(`[data-msg-id="${String(firstMid)}"]`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
  return true;
}

function initMcSceneFilterOptions() {
  if (!els.mcSceneFilter || els.mcSceneFilter.options.length > 1) return;
  for (const [sceneKey, label] of Object.entries(USAGE_SCENE_LABELS)) {
    const opt = mkMcEl("option", "", `${label} (${sceneKey})`);
    opt.value = sceneKey;
    els.mcSceneFilter.appendChild(opt);
  }
}

function syncMcScopeTabsDom() {
  if (!els.mcScopeTabs) return;
  for (const btn of els.mcScopeTabs.querySelectorAll("[data-mc-scope]")) {
    const active = btn.getAttribute("data-mc-scope") === state.mcPageScope;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
}

function renderModelCallsPage() {
  if (!els.mcTableWrap) return;
  syncMcScopeTabsDom();
  if (els.mcCountPill) els.mcCountPill.textContent = `${state.mcPageCalls.length} 条${state.mcPageHasMore ? "+" : ""}`;
  if (els.btnMcLoadMore) {
    els.btnMcLoadMore.classList.toggle("hidden", !state.mcPageHasMore);
    els.btnMcLoadMore.disabled = state.mcPageLoading;
    els.btnMcLoadMore.textContent = state.mcPageLoading ? "加载中..." : "加载更多";
  }
  els.mcTableWrap.textContent = "";
  if (state.mcPageLoading && !state.mcPageCalls.length) {
    els.mcTableWrap.appendChild(mkMcEl("div", "loading-state", "正在加载全站模型调用流水..."));
    return;
  }
  if (!state.mcPageCalls.length) {
    els.mcTableWrap.appendChild(mkMcEl("div", "usage-empty", "当前筛选条件下暂无模型调用记录。"));
    return;
  }
  const table = mkMcEl("table", "mc-table");
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  for (const h of ["时间", "场景与角色", "模型 / 域名", "会话 Key", "状态", "耗时", "Token（入 / 缓存% / 出 / 思）"]) {
    hr.appendChild(mkMcEl("th", "", h));
  }
  thead.appendChild(hr);
  const tbody = document.createElement("tbody");
  for (const c of state.mcPageCalls) {
    const scMeta = getModelCallSceneMeta(c.scene, c.role_label);
    const stMeta = formatModelCallStatus(c);
    const tr = mkMcEl("tr", stMeta.isError ? "is-error" : "");
    const tdScene = document.createElement("td");
    tdScene.appendChild(mkMcEl("span", `chat-call-badge ${scMeta.cls}`, `${scMeta.icon} ${scMeta.label}`));
    if (isBackgroundCall(c)) tdScene.append(document.createTextNode(" "), makeChatBadge("后台", "is-source"));
    const tdStatus = document.createElement("td");
    tdStatus.appendChild(mkMcEl("span", `mc-status-badge ${stMeta.cls}`, stMeta.label));
    tr.append(
      mkMcEl("td", "mono", formatChatTime(c.started_at, false)),
      tdScene,
      mkMcEl("td", "mono", c.provider_host ? `${c.model || "—"} · ${c.provider_host}` : c.model || "—"),
      mkMcEl("td", "mono", c.session_key || "—"),
      tdStatus,
      mkMcEl("td", "mono", formatLatencyShort(c.latency_ms) || "0ms"),
      mkMcEl("td", "mono", formatModelCallTokensSummary(c))
    );
    tr.addEventListener("click", () => { void openModelCallDetailModal(c.id); });
    tbody.appendChild(tr);
  }
  table.append(thead, tbody);
  els.mcTableWrap.appendChild(table);
}

async function loadModelCallsPage({ reset = true } = {}) {
  initMcSceneFilterOptions();
  if (!reset && (state.mcPageLoading || !state.mcPageHasMore || !state.mcPageNextBeforeId)) return;
  const reqSeq = ++state.mcPageReqSeq;
  state.mcPageLoading = true;
  if (reset) { state.mcPageCalls = []; state.mcPageHasMore = false; state.mcPageNextBeforeId = null; }
  renderModelCallsPage();
  const params = new URLSearchParams({ limit: "50" });
  if (state.mcPageScope === "bg") params.set("background_only", "1");
  if (state.mcPageScope === "errors") params.set("errors_only", "1");
  if (state.mcPageScene) params.set("scene", state.mcPageScene);
  if (state.mcPageSession) params.set("session_key", state.mcPageSession);
  if (!reset && state.mcPageNextBeforeId != null) params.set("before_id", String(state.mcPageNextBeforeId));
  try {
    const res = await apiFetch(`/api/model-calls?${params.toString()}`);
    if (reqSeq !== state.mcPageReqSeq) return;
    if (res.status === 401) { stopAllPolling(); openAuthModal("访问令牌无效或已过期，请重新验证。"); return; }
    if (!res.ok) { showToast(res.data?.detail || "加载模型调用流水失败。", "danger"); return; }
    const rows = Array.isArray(res.data?.calls) ? res.data.calls : [];
    state.mcPageCalls = reset ? rows : [...state.mcPageCalls, ...rows];
    state.mcPageHasMore = Boolean(res.data?.has_more);
    state.mcPageNextBeforeId = res.data?.next_before_id ?? null;
  } catch (err) {
    showToast(`加载模型调用流水失败：${err instanceof Error ? err.message : String(err)}`, "danger");
  } finally {
    if (reqSeq === state.mcPageReqSeq) { state.mcPageLoading = false; renderModelCallsPage(); }
  }
}

function renderChatTraceDrawer(summary, payloadRecord, loading = false) {
  if (!els.chatDrawerBody || !els.chatDrawerMeta) return;
  const sum = summary || {};
  const payload = payloadRecord?.payload || null;
  const modelCalls = Array.isArray(payloadRecord?.model_calls)
    ? payloadRecord.model_calls
    : [];

  syncChatDrawerTabsDom(modelCalls.length);

  els.chatDrawerMeta.textContent = "";
  if (sum.trace_id) els.chatDrawerMeta.appendChild(makeChatBadge(`ID: ${sum.trace_id}`));
  if (sum.source) els.chatDrawerMeta.appendChild(makeChatBadge(`来源: ${sum.source}`, "is-source"));
  const metaReason = sum.skip_reason || sum.reason;
  if (metaReason) els.chatDrawerMeta.appendChild(makeChatBadge(formatTraceReasonZh(metaReason)));
  const totalLat = formatLatencyShort(sum.total_latency_ms ?? sum.decision_latency_ms);
  if (totalLat) els.chatDrawerMeta.appendChild(makeChatBadge(`总耗时 ${totalLat}`));

  const activeTraceId = String(
    sum.trace_id || payloadRecord?.trace_id || state.chatSelectedTraceId || ""
  ).trim();
  if (els.btnChatCopyTraceId) {
    els.btnChatCopyTraceId.classList.toggle("hidden", !activeTraceId);
    els.btnChatCopyTraceId.dataset.traceId = activeTraceId;
    els.btnChatCopyTraceId.title = activeTraceId
      ? `复制 Trace ID：${activeTraceId}`
      : "复制当前 Trace ID";
  }
  if (els.btnChatTraceExpand) {
    els.btnChatTraceExpand.classList.toggle("hidden", loading || modelCalls.length === 0);
  }
  const llmMsgs = payload?.context?.llm_input_messages;
  if (els.btnChatCopyLlmMsgs) {
    els.btnChatCopyLlmMsgs.classList.toggle(
      "hidden",
      !(Array.isArray(llmMsgs) && llmMsgs.length > 0)
    );
  }

  els.chatDrawerBody.textContent = "";
  if (loading) {
    const ld = document.createElement("div");
    ld.className = "loading-state";
    ld.textContent = "正在加载全链路 Trace 与模型调用载荷...";
    els.chatDrawerBody.appendChild(ld);
    return;
  }

  if (state.chatDrawerTab !== "pipeline") {
    if (modelCalls.length === 0) {
      const box = document.createElement("div");
      box.className = "mc-empty-box";
      const txt = document.createElement("div");
      txt.textContent =
        "当前 Trace 暂无模型调用记录（历史 Trace 或零模型调用拦截）。";
      const switchBtn = document.createElement("button");
      switchBtn.type = "button";
      switchBtn.className = "btn btn-secondary btn-sm";
      switchBtn.textContent = "切换到业务流水线";
      switchBtn.addEventListener("click", () => switchChatDrawerTab("pipeline"));
      box.append(txt, switchBtn);
      els.chatDrawerBody.appendChild(box);
      return;
    }
    const activeCall =
      modelCalls.find((c) => c.id === state.chatSelectedCallId) || modelCalls[0];
    state.chatSelectedCallId = activeCall.id;
    els.chatDrawerBody.appendChild(
      renderModelCallWaterfall(modelCalls, activeCall.id, (cid) => {
        state.chatSelectedCallId = cid;
        renderChatTraceDrawer(sum, payloadRecord, false);
      })
    );
    els.chatDrawerBody.appendChild(renderModelCallInspector(activeCall, { wide: false }));
    return;
  }

  if (!payload) {
    const hint = document.createElement("div");
    hint.className = "trace-legacy-hint";
    hint.textContent =
      "历史精简遥测：未采集完整载荷（仅展示轻量摘要指标）。";
    els.chatDrawerBody.appendChild(hint);
  }

  const gate = payload?.gate || {};
  const dir = payload?.director && typeof payload.director === "object" ? payload.director : null;
  const ctx = payload?.context || {};
  const llm = payload?.llm || {};
  const deliv = payload?.delivery || {};

  // Stage 1: Gate & Director
  const stage1Reason = gate.skip_reason || gate.reason || sum.skip_reason || sum.reason || "";
  els.chatDrawerBody.appendChild(
    createTraceStage(
      "① 入站与门控判定（Gate & Director）",
      formatTraceReasonZh(stage1Reason),
      true,
      (body) => {
        const isSleep =
          stage1Reason === "filtered_sleep" || sum.source === "sleep";
        if (isSleep) {
          const sleepBox = document.createElement("div");
          sleepBox.className = "trace-sleep-box";
          sleepBox.textContent = gate.sleep_window
            ? `睡眠时段静默拦截（0 Token 零模型调用）· 睡眠窗口：${gate.sleep_window}`
            : "睡眠时段静默拦截（0 Token 零模型调用）";
          body.appendChild(sleepBox);
        }

        if (dir) {
          body.appendChild(renderDirectorTraceBlock(dir));
        }

        const batchIds = gate.batch_db_ids ?? sum.batch_db_ids;
        const replyProb = gate.reply_probability ?? sum.jev_reply_probability;
        const highProb =
          gate.high_effort_probability ?? sum.jev_high_effort_probability;
        body.appendChild(
          createTraceKvGrid([
            ["batch_db_ids", Array.isArray(batchIds) ? batchIds.join(", ") : "—"],
            ["reason", formatTraceReasonZh(gate.reason ?? sum.reason)],
            ["effort", gate.effort ?? sum.effort],
            ["effective_threshold", gate.effective_threshold],
            [
              "decision_latency_ms",
              formatLatencyShort(gate.decision_latency_ms ?? sum.decision_latency_ms),
            ],
            [
              "reply_probability",
              typeof replyProb === "number" ? replyProb.toFixed(4) : "—",
            ],
            [
              "high_effort_probability",
              typeof highProb === "number" ? highProb.toFixed(4) : "—",
            ],
            ["jev_model", sum.jev_model || "—"],
          ])
        );
        if (gate.jev_input != null) {
          body.appendChild(createTraceJsonViewer("jev_input（门控输入）", gate.jev_input));
        }
        if (gate.jev_raw_response != null) {
          body.appendChild(
            createTraceJsonViewer("jev_raw_response（门控原始响应）", gate.jev_raw_response)
          );
        }
      }
    )
  );

  // Stage 2: Context Assembly
  const hasCtx = Boolean(payload?.context);
  els.chatDrawerBody.appendChild(
    createTraceStage(
      "② 上下文装配（Context Assembly）",
      Array.isArray(llmMsgs) ? `${llmMsgs.length} 条消息` : "",
      hasCtx,
      (body) => {
        const newcomers = Array.isArray(ctx.newcomer_profiles_injected)
          ? ctx.newcomer_profiles_injected
          : [];
        const newcomerSummary = newcomers.length
          ? `${newcomers.length} 人（${newcomers
              .map((it) =>
                typeof it === "string"
                  ? it
                  : String(it?.label || it?.user_id || "未知")
              )
              .join("、")}）`
          : ctx.newcomer_profiles_injected != null &&
              !Array.isArray(ctx.newcomer_profiles_injected)
            ? String(ctx.newcomer_profiles_injected)
            : "无";
        const ctxKv = [
          ["persona_id", ctx.persona_id ?? sum.persona_id],
          ["newcomer_profiles_injected", newcomerSummary],
        ];
        if (ctx.target_topic_id != null) {
          ctxKv.push(["target_topic_id", `#${ctx.target_topic_id}`]);
        }
        if (ctx.reset_reason) {
          const resetReasonLabels = {
            sleep_wakeup: "睡醒切段 (sleep_wakeup)",
          };
          ctxKv.push([
            "reset_reason",
            resetReasonLabels[ctx.reset_reason] || ctx.reset_reason,
          ]);
        }
        if (ctx.compacted !== undefined && ctx.compacted !== null) {
          ctxKv.push(["compacted", ctx.compacted ? "是" : "否"]);
        }
        body.appendChild(createTraceKvGrid(ctxKv));

        if (ctx.continuity_debug && typeof ctx.continuity_debug === "object") {
          const cd = ctx.continuity_debug;
          const cdSub = document.createElement("div");
          cdSub.className = "trace-sub-label";
          cdSub.textContent = "话题连续性判定（continuity_debug）";
          body.appendChild(cdSub);
          body.appendChild(
            createTraceKvGrid([
              ["模型", cd.model || "—"],
              [
                "连续性概率",
                typeof cd.probability === "number" ? cd.probability.toFixed(4) : "—",
              ],
              ["是否延续", cd.should_continue ? "是 (continue)" : "否 (new_episode)"],
              ["是否降级", cd.degraded ? "是" : "否"],
            ])
          );
          if (cd.input_payload != null) {
            body.appendChild(
              createTraceJsonViewer("continuity_debug.input_payload", cd.input_payload)
            );
          }
          if (cd.raw_response != null) {
            body.appendChild(
              createTraceJsonViewer("continuity_debug.raw_response", cd.raw_response)
            );
          }
        }

        if (newcomers.length > 0) {
          const sub = document.createElement("div");
          sub.className = "trace-sub-label";
          sub.textContent = `动态注入新发言者画像（${newcomers.length}）`;
          const chips = document.createElement("div");
          chips.className = "trace-chip-list";
          for (const it of newcomers) {
            const c = document.createElement("span");
            c.className = "trace-chip";
            if (typeof it === "string") {
              c.textContent = it;
            } else {
              const name = String(it?.label || it?.user_id || "未知");
              c.textContent = it?.brief ? `${name}：${it.brief}` : name;
            }
            chips.appendChild(c);
          }
          body.append(sub, chips);
        }

        if (Array.isArray(ctx.matched_jargon) && ctx.matched_jargon.length > 0) {
          const sub = document.createElement("div");
          sub.className = "trace-sub-label";
          sub.textContent = `命中群黑话（${ctx.matched_jargon.length}）`;
          const chips = document.createElement("div");
          chips.className = "trace-chip-list";
          for (const j of ctx.matched_jargon) {
            const c = document.createElement("span");
            c.className = "trace-chip";
            c.textContent =
              typeof j === "string"
                ? j
                : j?.term
                  ? `${j.term}${j.meaning ? `: ${j.meaning}` : ""}`
                  : JSON.stringify(j);
            chips.appendChild(c);
          }
          body.append(sub, chips);
        }

        if (Array.isArray(llmMsgs) && llmMsgs.length > 0) {
          const sub = document.createElement("div");
          sub.className = "trace-sub-label";
          sub.textContent = `完整 llm_input_messages（${llmMsgs.length} 条）`;
          const list = document.createElement("div");
          list.className = "trace-llm-msg-list";
          const buildTraceLlmCard = (m, idx) => {
            const role = String(m?.role || "unknown");
            const text = formatMessageContentText(m?.content);
            const card = document.createElement("details");
            card.className = "trace-llm-msg-card";
            const head = document.createElement("summary");
            head.className = "trace-llm-msg-head";
            const roleBadge = document.createElement("span");
            roleBadge.className = `trace-role-badge role-${role}`;
            roleBadge.textContent = role;
            const idxSpan = document.createElement("span");
            idxSpan.className = "mono";
            idxSpan.textContent = `#${idx + 1}${m?.name ? ` (${m.name})` : ""}`;
            const charSpan = document.createElement("span");
            charSpan.className = "trace-msg-chars mono";
            charSpan.textContent = `${text.length} 字符`;
            const copyBtn = document.createElement("button");
            copyBtn.type = "button";
            copyBtn.className = "trace-copy-mini";
            copyBtn.textContent = "复制";
            copyBtn.addEventListener("click", (ev) => {
              ev.preventDefault();
              ev.stopPropagation();
              void copyTextToClipboard(text, `消息 #${idx + 1} (${role})`);
            });
            head.append(roleBadge, idxSpan, charSpan, copyBtn);

            const pre = document.createElement("pre");
            pre.className = "trace-pre mono";
            pre.textContent = text || "(empty)";
            card.append(head, pre);
            return card;
          };

          llmMsgs.forEach((m, idx) => {
            list.appendChild(buildTraceLlmCard(m, idx));
          });
          body.append(sub, list);
        }
      }
    )
  );

  // Stage 3: LLM & Tool-Loop
  const hasLlm = Boolean(payload?.llm);
  els.chatDrawerBody.appendChild(
    createTraceStage(
      "③ 主模型推理与工具循环（LLM & Tool-Loop）",
      llm.model || sum.llm_model || "",
      hasLlm,
      (body) => {
        const inOther = llm.input_other_tokens ?? sum.input_other_tokens;
        const inCached = llm.input_cached_tokens ?? sum.input_cached_tokens;
        const outTok = llm.output_tokens ?? sum.output_tokens;
        let hitRate = llm.cache_hit_rate;
        if (hitRate == null && (inOther != null || inCached != null)) {
          const tot = (Number(inOther) || 0) + (Number(inCached) || 0);
          hitRate = tot > 0 ? (Number(inCached) || 0) / tot : 0;
        }
        const hitStr =
          typeof hitRate === "number" ? `${(hitRate * 100).toFixed(1)}%` : "—";
        const presetId =
          llm.model_preset_id || payload?.delivery?.model_preset_id || "";
        const kvRows = [
          ["model", llm.model ?? sum.llm_model],
          ...(presetId ? [["model_preset", presetId]] : []),
          ["effort", llm.effort ?? sum.effort],
          ["steps", llm.steps ?? sum.steps],
          ["llm_latency_ms", formatLatencyShort(llm.llm_latency_ms ?? sum.llm_latency_ms)],
          ["未命中输入 / 缓存命中", `${inOther ?? "—"} / ${inCached ?? "—"}`],
          ["缓存命中率 / 输出", `${hitStr} / ${outTok ?? "—"}`],
        ];
        body.appendChild(createTraceKvGrid(kvRows));

        const toolSteps = Array.isArray(llm.tool_steps) ? llm.tool_steps : [];
        if (toolSteps.length > 0) {
          const sub = document.createElement("div");
          sub.className = "trace-sub-label";
          sub.textContent = `推理与工具步骤（${toolSteps.length}）`;
          body.appendChild(sub);
          toolSteps.forEach((step, idx) => {
            const card = document.createElement("div");
            card.className = "trace-step-card";
            const head = document.createElement("div");
            head.className = "chat-drawer-meta";
            const rb = document.createElement("span");
            rb.className = `trace-role-badge role-${step.role || "assistant"}`;
            rb.textContent = step.role || "step";
            const idxEl = document.createElement("span");
            idxEl.className = "mono";
            idxEl.textContent = `Step #${idx + 1}${step.name ? ` · ${step.name}` : ""}`;
            head.append(rb, idxEl);
            card.appendChild(head);

            if (step.reasoning_content) {
              card.appendChild(
                createTraceJsonViewer("reasoning_content（思考过程）", step.reasoning_content)
              );
            }
            if (Array.isArray(step.tool_calls) && step.tool_calls.length > 0) {
              card.appendChild(
                createTraceJsonViewer(
                  `tool_calls（${step.tool_calls.length} 次调用）`,
                  step.tool_calls,
                  true
                )
              );
            }
            if (step.role === "tool" && step.content != null) {
              card.appendChild(
                createTraceJsonViewer("tool 返回结果", formatMessageContentText(step.content))
              );
            }
            body.appendChild(card);
          });
        }

        if (llm.raw_reply != null || llm.reply_text != null) {
          const diff = document.createElement("div");
          diff.className = "trace-diff-grid";
          for (const [title, text] of [
            ["raw_reply（清洗前原文）", llm.raw_reply],
            ["reply_text（最终文本）", llm.reply_text],
          ]) {
            const box = document.createElement("div");
            box.className = "trace-diff-box";
            const t = document.createElement("div");
            t.className = "trace-diff-title";
            t.textContent = title;
            const pre = document.createElement("pre");
            pre.className = "trace-pre";
            pre.textContent = text == null ? "—" : String(text);
            box.append(t, pre);
            diff.appendChild(box);
          }
          body.appendChild(diff);
        }
      }
    )
  );

  // Stage 4: Sticker & Delivery
  const finalErr = deliv.error ?? sum.error;
  const delivSkipReason = deliv.skip_reason ?? sum.skip_reason ?? "";
  const isRecalledCancelled = delivSkipReason === "cancelled_recalled";
  const isStaleCancelled = delivSkipReason === "cancelled_stale";
  const isLowValueCancelled = delivSkipReason === "cancelled_low_value";
  const isCriticCancelled = delivSkipReason === "cancelled_critic";
  const isSpeakerNoReply = delivSkipReason === "speaker_no_reply";
  const hasDeliv =
    Boolean(payload?.delivery) ||
    Boolean(finalErr) ||
    isRecalledCancelled ||
    isStaleCancelled ||
    isLowValueCancelled ||
    isCriticCancelled ||
    isSpeakerNoReply;
  const stage4Badge = finalErr
    ? "异常"
    : isRecalledCancelled
      ? "目标已撤回"
      : isStaleCancelled
        ? "过时取消"
        : isLowValueCancelled
          ? "低价值拦截"
          : isCriticCancelled
            ? "品控闸拦截"
            : isSpeakerNoReply
              ? "主动弃权"
              : deliv.dry_run || sum.dry_run
                ? "DRY-RUN"
                : "";
  els.chatDrawerBody.appendChild(
    createTraceStage(
      "④ 表情包与出站结果（Sticker & Delivery）",
      stage4Badge,
      hasDeliv,
      (body) => {
        const isDry = deliv.dry_run ?? sum.dry_run;
        const pokeTargets = Array.isArray(deliv.poke_sent_targets)
          ? deliv.poke_sent_targets
          : [];
        const delivKv = [
          ["dry_run", isDry ? "是（未实际发往 QQ）" : "否"],
          ["reply_db_id", deliv.reply_db_id ?? sum.reply_db_id],
        ];
        if (deliv.should_quote !== undefined) {
          delivKv.push(["should_quote", deliv.should_quote ? "是" : "否"]);
        }
        if (delivSkipReason) {
          delivKv.push(["skip_reason", formatTraceReasonZh(delivSkipReason)]);
        }
        if (deliv.sticker_nudge !== undefined) {
          delivKv.push([
            "动态表情包轻推 (sticker_nudge)",
            deliv.sticker_nudge ? "已触发（尾段已轻推）" : "未触发",
          ]);
        }
        if (deliv.turns_since_last_sticker !== undefined) {
          delivKv.push([
            "距上次实发表情包",
            deliv.turns_since_last_sticker === null
              ? "近期无发送记录"
              : `${deliv.turns_since_last_sticker} 轮`,
          ]);
        }
        delivKv.push(
          [
            "sticker_queries",
            Array.isArray(deliv.sticker_queries)
              ? deliv.sticker_queries.join(", ") || "无"
              : "—",
          ],
          ["poke_sent_targets", pokeTargets.length ? pokeTargets.join(", ") : "无"]
        );
        body.appendChild(createTraceKvGrid(delivKv));

        if (deliv.stale_check && typeof deliv.stale_check === "object") {
          const sc = deliv.stale_check;
          const staleBox = document.createElement("div");
          staleBox.className = "trace-stale-box";
          const stTitle = document.createElement("div");
          stTitle.className = "trace-sub-label";
          const cancelCode = String(
            sc.cancel_reason || (sc.cancelled ? "cancelled_stale" : "")
          ).trim();
          if (cancelCode === "cancelled_low_value") {
            stTitle.textContent =
              "发送前质检（stale_check）· 发前质检拦截（空话/低价值） (cancelled_low_value)";
          } else if (sc.cancelled) {
            stTitle.textContent =
              "发送前质检（stale_check）· 已取消发送 (cancelled_stale)";
          } else {
            stTitle.textContent = "发送前质检（stale_check）· 校验通过";
          }
          staleBox.appendChild(stTitle);
          const sfProb =
            typeof sc.still_fits_prob === "number"
              ? sc.still_fits_prob
              : sc.probability;
          const scKv = [
            ["是否取消", sc.cancelled ? `是（${cancelCode || "cancelled_stale"}）` : "否"],
          ];
          if (
            sc.check_stale !== false ||
            typeof sfProb === "number" ||
            typeof sc.threshold === "number"
          ) {
            scKv.push([
              "适配概率 / 阈值",
              `${typeof sfProb === "number" ? sfProb.toFixed(4) : "—"} / ${
                typeof sc.threshold === "number" ? sc.threshold.toFixed(2) : "—"
              }`,
            ]);
          }
          if (
            typeof sc.meaningful_prob === "number" ||
            typeof sc.meaningful_threshold === "number" ||
            sc.check_low_value
          ) {
            scKv.push([
              "价值概率 / 阈值",
              `${
                typeof sc.meaningful_prob === "number"
                  ? sc.meaningful_prob.toFixed(4)
                  : "—"
              } / ${
                typeof sc.meaningful_threshold === "number"
                  ? sc.meaningful_threshold.toFixed(2)
                  : "—"
              }`,
            ]);
          }
          scKv.push(
            ["期间新消息数", sc.new_message_count ?? "—"],
            ["是否降级", sc.degraded ? "是（Fail-Open）" : "否"]
          );
          if (sc.cancel_reason) {
            scKv.push(["取消原因", formatTraceReasonZh(sc.cancel_reason)]);
          }
          if (sc.poke_already_sent) {
            scKv.push(["拍一拍状态", "已先执行 send_poke"]);
          }
          if (sc.error) {
            scKv.push(["检查错误", sc.error]);
          }
          if (sc.draft_preview) {
            scKv.push(["草稿预览", sc.draft_preview]);
          }
          staleBox.appendChild(createTraceKvGrid(scKv));
          body.appendChild(staleBox);
        }

        if (deliv.critic_gate && typeof deliv.critic_gate === "object") {
          const cg = deliv.critic_gate;
          const criticBox = document.createElement("div");
          criticBox.className = "trace-stale-box";
          const cgTitle = document.createElement("div");
          cgTitle.className = "trace-sub-label";
          const verdict = String(cg.verdict || "").toUpperCase();
          if (verdict === "DROP") {
            cgTitle.textContent =
              "发前品控闸（Critic Gate）· 已拦截 (DROP / cancelled_critic)";
          } else if (cg.degraded) {
            cgTitle.textContent = "发前品控闸（Critic Gate）· 降级放行 (Fail-Open)";
          } else {
            cgTitle.textContent = "发前品控闸（Critic Gate）· 审稿通过 (PASS)";
          }
          criticBox.appendChild(cgTitle);
          const cgKv = [
            ["判定结果", verdict || "—"],
            ["判定理由", cg.reason || "—"],
            [
              "审稿耗时",
              typeof cg.latency_ms === "number"
                ? `${cg.latency_ms.toFixed(1)} ms`
                : "—",
            ],
            ["是否降级", cg.degraded ? "是（Fail-Open）" : "否"],
          ];
          if (cg.error) {
            cgKv.push(["检查错误", cg.error]);
          }
          if (cg.draft_preview) {
            cgKv.push(["草稿预览", cg.draft_preview]);
          }
          criticBox.appendChild(createTraceKvGrid(cgKv));
          body.appendChild(criticBox);
        }

        if (
          Array.isArray(deliv.reply_refs_matched) &&
          deliv.reply_refs_matched.length > 0
        ) {
          const sub = document.createElement("div");
          sub.className = "trace-sub-label";
          sub.textContent = `命中情景回复参考（${deliv.reply_refs_matched.length}）`;
          const chips = document.createElement("div");
          chips.className = "trace-chip-list";
          for (const rr of deliv.reply_refs_matched) {
            const c = document.createElement("span");
            c.className = "trace-chip";
            c.textContent = formatReplyRefMatchLabel(rr);
            chips.appendChild(c);
          }
          body.append(sub, chips);
        }

        if (Array.isArray(deliv.stickers_sent) && deliv.stickers_sent.length > 0) {
          const sub = document.createElement("div");
          sub.className = "trace-sub-label";
          sub.textContent = `已发送表情包（${deliv.stickers_sent.length}）`;
          const chips = document.createElement("div");
          chips.className = "trace-chip-list";
          for (const st of deliv.stickers_sent) {
            const c = document.createElement("span");
            c.className = "trace-chip";
            c.textContent = `[${st.category || "sticker"}] ${st.description || st.id || ""}`;
            chips.appendChild(c);
          }
          body.append(sub, chips);
        }

        if (deliv.sticker_debug != null) {
          body.appendChild(
            createTraceJsonViewer("sticker_debug（表情包检索调试）", deliv.sticker_debug)
          );
        }

        if (finalErr) {
          const errBox = document.createElement("div");
          errBox.className = "trace-error-box";
          errBox.textContent = `错误详情：${finalErr}`;
          body.appendChild(errBox);
        }
      }
    )
  );
}

/* ---------- Character KB Page ---------- */

const CHARKB_SHA256_RE = /^[0-9a-f]{64}$/;
const CHARKB_STATUS_META = {
  active: { label: "生效中", cls: "charkb-badge-active" },
  pending_review: { label: "待审核", cls: "charkb-badge-pending" },
  disabled: { label: "已禁用", cls: "charkb-badge-disabled" },
};
const CHARKB_SOURCE_LABELS = {
  manual: "手动录入",
  detective_auto: "侦探发现",
  seed: "预置词条",
};
const CHARKB_TRAIT_FIELDS = [
  ["hair", "发色/发型"],
  ["eyes", "瞳色"],
  ["ears_or_horns", "耳朵/角"],
  ["headwear", "头饰"],
  ["outfit", "服饰"],
  ["distinguishing", "标志特征"],
];

function splitCommaOrLineList(text) {
  return String(text || "")
    .split(/[,，、\n\r]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function splitLineList(text) {
  return String(text || "")
    .split(/[\n\r]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function renderCharKbAvatarBox(container, sha256, labelText) {
  if (!container) return;
  container.replaceChildren();
  const initial = (String(labelText || "").trim().slice(0, 1) || "?").toUpperCase();

  const renderFallback = () => {
    container.replaceChildren();
    const fb = document.createElement("div");
    fb.className = "charkb-avatar-fallback";
    fb.textContent = initial;
    container.appendChild(fb);
  };

  const cleanedSha = String(sha256 || "").trim();
  if (!CHARKB_SHA256_RE.test(cleanedSha)) {
    renderFallback();
    return;
  }
  const img = document.createElement("img");
  img.className = "charkb-thumb-img";
  img.alt = labelText ? `${labelText} 参考图` : "角色参考图";
  container.appendChild(img);
  bindMediaImgSrc(
    img,
    `charkb:${cleanedSha}`,
    `/api/media/${encodeURIComponent(cleanedSha)}`,
    () => {
      if (img.isConnected && container.contains(img)) {
        renderFallback();
      }
    }
  );
}

function renderCharKbSummary() {
  if (!els.charKbKpiGrid) return;
  const stats = state.charKbStats || {};
  const byStatus = stats.by_status || {};
  const bySource = stats.by_source || {};

  const kpis = [
    {
      label: "总角色数",
      value: String(stats.total ?? 0),
      sub: `手动 ${bySource.manual ?? 0} · 预置 ${bySource.seed ?? 0}`,
      cls: "",
    },
    {
      label: "生效中",
      value: String(byStatus.active ?? 0),
      sub: "参与 Step 2 符号初筛与裁定",
      cls: "is-success",
    },
    {
      label: "待审核（侦探发现）",
      value: String(byStatus.pending_review ?? 0),
      sub: `侦探累计发现 ${bySource.detective_auto ?? 0} 条`,
      cls: (byStatus.pending_review ?? 0) > 0 ? "is-warning" : "",
    },
    {
      label: "累计命中数",
      value: String(stats.total_hits ?? 0),
      sub: `已禁用 ${byStatus.disabled ?? 0} 条`,
      cls: "",
    },
  ];

  els.charKbKpiGrid.replaceChildren();
  for (const item of kpis) {
    const card = document.createElement("div");
    card.className = `charkb-kpi-card${item.cls ? ` ${item.cls}` : ""}`;
    const lbl = document.createElement("div");
    lbl.className = "charkb-kpi-label";
    lbl.textContent = item.label;
    const val = document.createElement("div");
    val.className = "charkb-kpi-value mono";
    val.textContent = item.value;
    const sub = document.createElement("div");
    sub.className = "charkb-kpi-sub";
    sub.textContent = item.sub;
    card.append(lbl, val, sub);
    els.charKbKpiGrid.appendChild(card);
  }

  if (els.charKbPipelineBadges) {
    els.charKbPipelineBadges.replaceChildren();
    const pipe = state.charKbPipeline || {};
    const badges = [
      {
        on: Boolean(pipe.wd_tagger_enabled),
        text: pipe.wd_tagger_enabled
          ? `WD-Tagger 已开启（直出阈值 ${pipe.wd_char_threshold ?? 0.85}）`
          : "WD-Tagger 未开启",
      },
      {
        on: Boolean(pipe.character_kb_enabled),
        text: pipe.character_kb_enabled ? "角色库初筛 已开启" : "角色库初筛 未开启",
      },
      {
        on: Boolean(pipe.detective_enabled),
        text: pipe.detective_enabled
          ? `异步侦探 已开启（每日上限 ${pipe.detective_daily_limit ?? 20}）`
          : "异步侦探 未开启",
      },
    ];
    for (const b of badges) {
      const span = document.createElement("span");
      span.className = `charkb-pipe-badge ${b.on ? "is-on" : "is-off"}`;
      const dot = document.createElement("span");
      dot.className = "charkb-pipe-dot";
      dot.setAttribute("aria-hidden", "true");
      const txt = document.createElement("span");
      txt.textContent = b.text;
      span.append(dot, txt);
      els.charKbPipelineBadges.appendChild(span);
    }
  }
}

function buildCharKbCard(item) {
  const card = document.createElement("article");
  const statusCls =
    item.status === "pending_review"
      ? " is-pending"
      : item.status === "disabled"
        ? " is-disabled"
        : "";
  card.className = `charkb-card${statusCls}`;

  const head = document.createElement("div");
  head.className = "charkb-card-head";

  const thumbWrap = document.createElement("div");
  thumbWrap.className = "charkb-thumb-wrap";
  renderCharKbAvatarBox(thumbWrap, item.sample_sha256, item.name);

  const info = document.createElement("div");
  info.className = "charkb-head-info";

  const nameRow = document.createElement("div");
  nameRow.className = "charkb-name-row";
  const nameEl = document.createElement("span");
  nameEl.className = "charkb-name";
  nameEl.textContent = item.name || item.id;
  nameRow.appendChild(nameEl);
  if (item.work) {
    const workBadge = document.createElement("span");
    workBadge.className = "charkb-work-badge";
    workBadge.textContent = item.work;
    nameRow.appendChild(workBadge);
  }
  info.appendChild(nameRow);

  if (Array.isArray(item.aliases) && item.aliases.length > 0) {
    const aliasEl = document.createElement("div");
    aliasEl.className = "charkb-aliases";
    aliasEl.textContent = `别名：${item.aliases.join(" / ")}`;
    info.appendChild(aliasEl);
  }

  const metaRow = document.createElement("div");
  metaRow.className = "charkb-meta-row";

  const stMeta = CHARKB_STATUS_META[item.status] || {
    label: item.status || "未知",
    cls: "charkb-badge-disabled",
  };
  const stBadge = document.createElement("span");
  stBadge.className = `charkb-badge ${stMeta.cls}`;
  stBadge.textContent = stMeta.label;
  metaRow.appendChild(stBadge);

  const srcBadge = document.createElement("span");
  srcBadge.className = "charkb-badge charkb-badge-source";
  srcBadge.textContent = CHARKB_SOURCE_LABELS[item.source] || item.source || "manual";
  metaRow.appendChild(srcBadge);

  const hitsBadge = document.createElement("span");
  hitsBadge.className = "charkb-badge charkb-badge-hits mono";
  hitsBadge.textContent = `命中 ${item.hit_count ?? 0}`;
  metaRow.appendChild(hitsBadge);

  if (item.wd_tag) {
    const wdBadge = document.createElement("span");
    wdBadge.className = "charkb-badge charkb-badge-wdtag mono";
    wdBadge.title = "WD-Tagger 词表直出绑定";
    wdBadge.textContent = `wd:${item.wd_tag}`;
    metaRow.appendChild(wdBadge);
  }
  info.appendChild(metaRow);
  head.append(thumbWrap, info);
  card.appendChild(head);

  if (Array.isArray(item.core_wd_tags) && item.core_wd_tags.length > 0) {
    const tagsWrap = document.createElement("div");
    tagsWrap.className = "charkb-tags-wrap";
    for (const tag of item.core_wd_tags) {
      const pill = document.createElement("span");
      pill.className = "charkb-tag-pill mono";
      pill.textContent = tag;
      tagsWrap.appendChild(pill);
    }
    card.appendChild(tagsWrap);
  }

  const traits = item.traits && typeof item.traits === "object" ? item.traits : {};
  const visibleTraits = CHARKB_TRAIT_FIELDS.filter(
    ([k]) => typeof traits[k] === "string" && traits[k].trim()
  );
  if (visibleTraits.length > 0) {
    const tGrid = document.createElement("div");
    tGrid.className = "charkb-traits-grid";
    for (const [k, label] of visibleTraits) {
      const tItem = document.createElement("div");
      tItem.className = "charkb-trait-item";
      const tLbl = document.createElement("span");
      tLbl.className = "charkb-trait-label";
      tLbl.textContent = label;
      const tVal = document.createElement("span");
      tVal.className = "charkb-trait-val";
      tVal.textContent = traits[k].trim();
      tItem.append(tLbl, tVal);
      tGrid.appendChild(tItem);
    }
    card.appendChild(tGrid);
  }

  const mustList = Array.isArray(traits.must_match)
    ? traits.must_match.filter((x) => typeof x === "string" && x.trim())
    : [];
  const antiList = Array.isArray(traits.anti_confusion)
    ? traits.anti_confusion.filter((x) => typeof x === "string" && x.trim())
    : [];
  if (mustList.length > 0 || antiList.length > 0) {
    const rulesStack = document.createElement("div");
    rulesStack.className = "charkb-rules-stack";
    if (mustList.length > 0) {
      const box = document.createElement("div");
      box.className = "charkb-rule-box is-must";
      const title = document.createElement("div");
      title.className = "charkb-rule-title";
      title.textContent = `必中硬特征 (${mustList.length})`;
      const ul = document.createElement("ul");
      ul.className = "charkb-rule-list";
      for (const rule of mustList) {
        const li = document.createElement("li");
        li.textContent = rule;
        ul.appendChild(li);
      }
      box.append(title, ul);
      rulesStack.appendChild(box);
    }
    if (antiList.length > 0) {
      const box = document.createElement("div");
      box.className = "charkb-rule-box is-anti";
      const title = document.createElement("div");
      title.className = "charkb-rule-title";
      title.textContent = `一票否决防混淆 (${antiList.length})`;
      const ul = document.createElement("ul");
      ul.className = "charkb-rule-list";
      for (const rule of antiList) {
        const li = document.createElement("li");
        li.textContent = rule;
        ul.appendChild(li);
      }
      box.append(title, ul);
      rulesStack.appendChild(box);
    }
    card.appendChild(rulesStack);
  }

  if (item.lore_and_memes) {
    const lore = document.createElement("div");
    lore.className = "charkb-lore";
    lore.textContent = item.lore_and_memes;
    card.appendChild(lore);
  }

  const actions = document.createElement("div");
  actions.className = "charkb-card-actions";

  if (item.status === "pending_review") {
    const approveBtn = document.createElement("button");
    approveBtn.type = "button";
    approveBtn.className = "btn btn-sm charkb-btn-approve";
    approveBtn.textContent = "通过审核";
    approveBtn.addEventListener("click", () => {
      void handleCharKbSetStatus(
        item.id,
        "active",
        `已通过「${item.name}」审核并启用。`,
        approveBtn
      );
    });
    actions.appendChild(approveBtn);
  }

  const editBtn = document.createElement("button");
  editBtn.type = "button";
  editBtn.className = "btn btn-secondary btn-sm";
  editBtn.textContent = "编辑";
  editBtn.addEventListener("click", () => openCharKbModal("edit", item));
  actions.appendChild(editBtn);

  const toggleBtn = document.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.className = "btn btn-secondary btn-sm";
  const nextStatus = item.status === "disabled" ? "active" : "disabled";
  toggleBtn.textContent = item.status === "disabled" ? "启用" : "禁用";
  toggleBtn.addEventListener("click", () => {
    void handleCharKbSetStatus(
      item.id,
      nextStatus,
      nextStatus === "active"
        ? `已启用「${item.name}」。`
        : `已禁用「${item.name}」。`,
      toggleBtn
    );
  });
  actions.appendChild(toggleBtn);

  const delBtn = document.createElement("button");
  delBtn.type = "button";
  delBtn.className = "btn btn-danger btn-sm";
  delBtn.textContent = "删除";
  delBtn.addEventListener("click", () => {
    void handleCharKbDelete(item, delBtn);
  });
  actions.appendChild(delBtn);

  card.appendChild(actions);
  return card;
}

function renderCharKbGrid() {
  if (!els.charKbGrid) return;
  els.charKbGrid.replaceChildren();
  if (els.charKbResultCount) {
    els.charKbResultCount.textContent = `${state.charKbTotal} 条`;
  }
  if (state.charKbLoading && state.charKbItems.length === 0) {
    const loading = document.createElement("div");
    loading.className = "loading-state";
    loading.textContent = "正在加载角色知识库...";
    els.charKbGrid.appendChild(loading);
    return;
  }
  if (state.charKbError && state.charKbItems.length === 0) {
    const errBox = document.createElement("div");
    errBox.className = "loading-state";
    errBox.textContent = state.charKbError;
    els.charKbGrid.appendChild(errBox);
    return;
  }
  if (!state.charKbItems.length) {
    const empty = document.createElement("div");
    empty.className = "loading-state";
    empty.textContent =
      state.charKbQuery || state.charKbStatus || state.charKbSource
        ? "当前筛选条件下没有匹配的角色卡片。"
        : "角色知识库暂无条目，点击右上角「+ 新建角色」开始录入。";
    els.charKbGrid.appendChild(empty);
    return;
  }
  for (const item of state.charKbItems) {
    els.charKbGrid.appendChild(buildCharKbCard(item));
  }
}

async function loadCharacterKb() {
  const seq = ++state.charKbReqSeq;
  state.charKbLoading = true;
  state.charKbError = "";
  if (state.charKbItems.length === 0 && els.charKbGrid) {
    renderCharKbGrid();
  }
  const params = new URLSearchParams();
  if (state.charKbStatus) params.set("status", state.charKbStatus);
  if (state.charKbSource) params.set("source", state.charKbSource);
  if (state.charKbQuery) params.set("q", state.charKbQuery);
  params.set("limit", "200");
  try {
    const res = await apiFetch(`/api/character-kb?${params.toString()}`);
    if (seq !== state.charKbReqSeq) return;
    if (res.status === 401) {
      state.charKbLoading = false;
      state.charKbError = "需要身份验证后才能查看角色知识库，请先登录。";
      if (state.charKbStats === null) {
        renderCharKbSummary();
      }
      renderCharKbGrid();
      openAuthModal();
      return;
    }
    if (!res.ok || !res.data) {
      const msg = (res.data && res.data.detail) || "加载角色知识库失败。";
      state.charKbLoading = false;
      state.charKbError = msg;
      if (state.charKbStats === null) {
        renderCharKbSummary();
      }
      renderCharKbGrid();
      showToast(msg, "danger");
      return;
    }
    state.charKbLoading = false;
    state.charKbError = "";
    state.charKbItems = Array.isArray(res.data.characters)
      ? res.data.characters
      : [];
    state.charKbTotal = Number(res.data.total ?? state.charKbItems.length);
    state.charKbStats = res.data.stats || null;
    state.charKbPipeline = res.data.pipeline || null;
    renderCharKbSummary();
    renderCharKbGrid();
  } catch (err) {
    if (seq !== state.charKbReqSeq) return;
    const msg = `加载角色知识库失败：${err.message || err}`;
    state.charKbLoading = false;
    state.charKbError = msg;
    if (state.charKbStats === null) {
      renderCharKbSummary();
    }
    renderCharKbGrid();
    showToast(msg, "danger");
  } finally {
    if (seq === state.charKbReqSeq) {
      state.charKbLoading = false;
    }
  }
}

async function handleCharKbSetStatus(charId, newStatus, successMsg, triggerBtn = null) {
  if (triggerBtn) {
    if (triggerBtn.disabled) return;
    triggerBtn.disabled = true;
  }
  try {
    const res = await apiFetch(
      `/api/character-kb/${encodeURIComponent(charId)}/status`,
      {
        method: "POST",
        body: JSON.stringify({ status: newStatus }),
      }
    );
    if (res.status === 401) {
      openAuthModal();
      return;
    }
    if (!res.ok) {
      showToast((res.data && res.data.detail) || "更新角色状态失败。", "danger");
      return;
    }
    showToast(successMsg || "已更新角色状态。", "success");
    await loadCharacterKb();
  } catch (err) {
    showToast(`更新状态失败：${err.message || err}`, "danger");
  } finally {
    if (triggerBtn && triggerBtn.isConnected) {
      triggerBtn.disabled = false;
    }
  }
}

async function handleCharKbDelete(item, triggerBtn = null) {
  if (triggerBtn && triggerBtn.disabled) return;
  if (!window.confirm(`确定要删除角色「${item.name}」(${item.id}) 吗？此操作不可撤销。`)) {
    return;
  }
  if (triggerBtn) triggerBtn.disabled = true;
  try {
    const res = await apiFetch(
      `/api/character-kb/${encodeURIComponent(item.id)}`,
      { method: "DELETE" }
    );
    if (res.status === 401) {
      openAuthModal();
      return;
    }
    if (!res.ok) {
      showToast((res.data && res.data.detail) || "删除角色失败。", "danger");
      return;
    }
    showToast(`已删除角色「${item.name}」。`, "success");
    await loadCharacterKb();
  } catch (err) {
    showToast(`删除角色失败：${err.message || err}`, "danger");
  } finally {
    if (triggerBtn && triggerBtn.isConnected) {
      triggerBtn.disabled = false;
    }
  }
}

function setCharKbModalError(msg) {
  if (!els.charKbModalError) return;
  if (msg) {
    els.charKbModalError.textContent = msg;
    els.charKbModalError.classList.remove("hidden");
  } else {
    els.charKbModalError.textContent = "";
    els.charKbModalError.classList.add("hidden");
  }
}

function restoreCharKbFocus() {
  const target = state.charKbLastFocusEl;
  state.charKbLastFocusEl = null;
  if (target && target.isConnected && typeof target.focus === "function") {
    target.focus();
  }
}

function openCharKbModal(mode, item = null) {
  if (!els.charKbModal) return;
  state.charKbLastFocusEl =
    document.activeElement instanceof HTMLElement ? document.activeElement : null;
  state.charKbModal = {
    mode,
    charId: mode === "edit" && item ? item.id : "",
  };
  setCharKbModalError("");
  const isEdit = mode === "edit" && item !== null;
  els.charKbModalTitle.textContent = isEdit
    ? `编辑角色：${item.name}`
    : "新建角色卡片";
  els.charKbFieldName.value = isEdit ? item.name || "" : "";
  els.charKbFieldWork.value = isEdit ? item.work || "" : "";
  els.charKbFieldId.value = isEdit ? item.id || "" : "";
  els.charKbFieldId.readOnly = isEdit;
  els.charKbFieldWdTag.value = isEdit ? item.wd_tag || "" : "";
  els.charKbFieldStatus.value = isEdit ? item.status || "active" : "active";
  els.charKbFieldSource.value = isEdit ? item.source || "manual" : "manual";
  els.charKbFieldAliases.value =
    isEdit && Array.isArray(item.aliases) ? item.aliases.join(", ") : "";
  els.charKbFieldCoreTags.value =
    isEdit && Array.isArray(item.core_wd_tags)
      ? item.core_wd_tags.join(", ")
      : "";
  els.charKbFieldSha256.value = isEdit ? item.sample_sha256 || "" : "";

  const traits = isEdit && item.traits && typeof item.traits === "object" ? item.traits : {};
  els.charKbFieldHair.value = traits.hair || "";
  els.charKbFieldEyes.value = traits.eyes || "";
  els.charKbFieldEars.value = traits.ears_or_horns || "";
  els.charKbFieldHeadwear.value = traits.headwear || "";
  els.charKbFieldOutfit.value = traits.outfit || "";
  els.charKbFieldDistinguishing.value = traits.distinguishing || "";
  els.charKbFieldMustMatch.value = Array.isArray(traits.must_match)
    ? traits.must_match.join("\n")
    : "";
  els.charKbFieldAntiConfusion.value = Array.isArray(traits.anti_confusion)
    ? traits.anti_confusion.join("\n")
    : "";
  els.charKbFieldLore.value = isEdit ? item.lore_and_memes || "" : "";

  renderCharKbAvatarBox(
    els.charKbModalAvatar,
    els.charKbFieldSha256.value,
    els.charKbFieldName.value || "角"
  );
  els.charKbModal.classList.remove("hidden");
  els.charKbFieldName.focus();
}

function closeCharKbModal(force = false) {
  if (!force && state.charKbSaving) return;
  state.charKbModal = null;
  if (els.charKbModal) {
    els.charKbModal.classList.add("hidden");
  }
  setCharKbModalError("");
  restoreCharKbFocus();
}

async function handleCharKbSave(ev) {
  ev.preventDefault();
  if (!state.charKbModal || state.charKbSaving) return;
  const name = els.charKbFieldName.value.trim();
  if (!name) {
    setCharKbModalError("请填写角色名称。");
    els.charKbFieldName.focus();
    return;
  }
  const sha256 = els.charKbFieldSha256.value.trim();
  if (sha256 && !CHARKB_SHA256_RE.test(sha256)) {
    setCharKbModalError("参考图 SHA-256 必须为空或 64 位小写十六进制哈希。");
    els.charKbFieldSha256.focus();
    return;
  }

  const traits = {};
  const traitInputs = [
    ["hair", els.charKbFieldHair],
    ["eyes", els.charKbFieldEyes],
    ["ears_or_horns", els.charKbFieldEars],
    ["headwear", els.charKbFieldHeadwear],
    ["outfit", els.charKbFieldOutfit],
    ["distinguishing", els.charKbFieldDistinguishing],
  ];
  for (const [k, inputEl] of traitInputs) {
    const val = inputEl.value.trim();
    if (val) traits[k] = val;
  }
  const mustMatch = splitLineList(els.charKbFieldMustMatch.value);
  if (mustMatch.length > 0) traits.must_match = mustMatch;
  const antiConfusion = splitLineList(els.charKbFieldAntiConfusion.value);
  if (antiConfusion.length > 0) traits.anti_confusion = antiConfusion;

  const payload = {
    name,
    work: els.charKbFieldWork.value.trim(),
    wd_tag: els.charKbFieldWdTag.value.trim(),
    status: els.charKbFieldStatus.value,
    source: els.charKbFieldSource.value,
    aliases: splitCommaOrLineList(els.charKbFieldAliases.value),
    core_wd_tags: splitCommaOrLineList(els.charKbFieldCoreTags.value),
    sample_sha256: sha256,
    traits,
    lore_and_memes: els.charKbFieldLore.value.trim(),
  };
  if (state.charKbModal.mode === "create") {
    const customId = els.charKbFieldId.value.trim();
    if (customId) payload.id = customId;
  }

  state.charKbSaving = true;
  els.charKbModalSave.disabled = true;
  setCharKbModalError("");
  try {
    const isEdit = state.charKbModal.mode === "edit";
    const url = isEdit
      ? `/api/character-kb/${encodeURIComponent(state.charKbModal.charId)}`
      : "/api/character-kb";
    const res = await apiFetch(url, {
      method: isEdit ? "PUT" : "POST",
      body: JSON.stringify(payload),
    });
    if (res.status === 401) {
      openAuthModal();
      return;
    }
    if (!res.ok) {
      setCharKbModalError((res.data && res.data.detail) || "保存角色失败。");
      return;
    }
    closeCharKbModal(true);
    showToast(isEdit ? `已更新角色「${name}」。` : `已新建角色「${name}」。`, "success");
    await loadCharacterKb();
  } catch (err) {
    setCharKbModalError(`保存失败：${err.message || err}`);
  } finally {
    state.charKbSaving = false;
    els.charKbModalSave.disabled = false;
  }
}

function setCharKbInvError(msg) {
  if (!els.charKbInvError) return;
  if (msg) {
    els.charKbInvError.textContent = msg;
    els.charKbInvError.classList.remove("hidden");
  } else {
    els.charKbInvError.textContent = "";
    els.charKbInvError.classList.add("hidden");
  }
}

function openCharKbInvestigateModal() {
  if (!els.charKbInvModal) return;
  state.charKbLastFocusEl =
    document.activeElement instanceof HTMLElement ? document.activeElement : null;
  state.charKbInvestigateOpen = true;
  state.charKbInvReqSeq += 1;
  setCharKbInvError("");
  if (els.charKbInvResult) {
    els.charKbInvResult.replaceChildren();
    els.charKbInvResult.classList.add("hidden");
  }
  renderCharKbAvatarBox(
    els.charKbInvAvatar,
    els.charKbInvSha256 ? els.charKbInvSha256.value : "",
    "查"
  );
  els.charKbInvModal.classList.remove("hidden");
  if (els.charKbInvSha256) els.charKbInvSha256.focus();
}

function closeCharKbInvestigateModal() {
  state.charKbInvestigateOpen = false;
  state.charKbInvReqSeq += 1;
  if (els.charKbInvModal) {
    els.charKbInvModal.classList.add("hidden");
  }
  setCharKbInvError("");
  restoreCharKbFocus();
}

function renderCharKbInvestigateResult(data) {
  if (!els.charKbInvResult) return;
  els.charKbInvResult.replaceChildren();
  els.charKbInvResult.classList.remove("hidden");

  if (data.mode === "preview") {
    if (!data.wd_available) {
      const msg = document.createElement("div");
      msg.textContent = data.message || "WD-Tagger 当前不可用。";
      els.charKbInvResult.appendChild(msg);
      return;
    }
    const wd = data.wd_result || {};
    const sec1 = document.createElement("div");
    sec1.className = "charkb-inv-section";
    const t1 = document.createElement("div");
    t1.className = "charkb-inv-section-title";
    t1.textContent = `WD-Tagger 推理结果（${wd.infer_ms ?? 0} ms · 动漫角色：${wd.is_anime_character ? "是" : "否"}）`;
    sec1.appendChild(t1);

    if (wd.top_character) {
      const topRow = document.createElement("div");
      topRow.className = "mono";
      topRow.textContent = `Top Character: ${wd.top_character} (${Number(wd.top_character_prob || 0).toFixed(3)})`;
      sec1.appendChild(topRow);
    }
    if (data.direct_match) {
      const dm = document.createElement("div");
      dm.textContent = `词表直出命中知识库：${data.direct_match.name} (${data.direct_match.work || "未知作品"})`;
      sec1.appendChild(dm);
    }
    const tags = wd.general_tags && typeof wd.general_tags === "object"
      ? Object.entries(wd.general_tags)
      : [];
    if (tags.length > 0) {
      const pills = document.createElement("div");
      pills.className = "charkb-tags-wrap";
      for (const [k, v] of tags.slice(0, 24)) {
        const p = document.createElement("span");
        p.className = "charkb-tag-pill mono";
        p.textContent = `${k} ${Number(v).toFixed(2)}`;
        pills.appendChild(p);
      }
      sec1.appendChild(pills);
    }
    els.charKbInvResult.appendChild(sec1);

    const sec2 = document.createElement("div");
    sec2.className = "charkb-inv-section";
    const cands = Array.isArray(data.kb_candidates) ? data.kb_candidates : [];
    const t2 = document.createElement("div");
    t2.className = "charkb-inv-section-title";
    t2.textContent = `Step 2 符号初筛候选（${cands.length} 条）`;
    sec2.appendChild(t2);

    if (cands.length === 0) {
      const none = document.createElement("div");
      none.textContent = "未命中任何活跃角色卡片。";
      sec2.appendChild(none);
    } else {
      for (const c of cands) {
        const row = document.createElement("div");
        row.className = "charkb-inv-cand";
        const ch = c.character || {};
        const head = document.createElement("div");
        head.textContent = `${ch.name || ch.id} (${ch.work || "未知作品"}) — 分数 ${Number(c.score || 0).toFixed(3)} · 命中 ${c.matched_count || 0} 标签`;
        row.appendChild(head);
        if (Array.isArray(c.matched_tags) && c.matched_tags.length > 0) {
          const mp = document.createElement("div");
          mp.className = "charkb-tags-wrap";
          for (const mt of c.matched_tags) {
            const pill = document.createElement("span");
            pill.className = "charkb-tag-pill mono";
            pill.textContent = mt;
            mp.appendChild(pill);
          }
          row.appendChild(mp);
        }
        sec2.appendChild(row);
      }
    }
    els.charKbInvResult.appendChild(sec2);
    return;
  }

  const outcome = data.outcome || {};
  const sec = document.createElement("div");
  sec.className = "charkb-inv-section";
  const title = document.createElement("div");
  title.className = "charkb-inv-section-title";
  title.textContent = `侦探查证结果：${outcome.status || "unknown"}`;
  sec.appendChild(title);

  if (outcome.reason) {
    const r = document.createElement("div");
    r.textContent = `结论说明：${outcome.reason}`;
    sec.appendChild(r);
  }
  if (Array.isArray(outcome.search_queries) && outcome.search_queries.length > 0) {
    const q = document.createElement("div");
    q.textContent = `检索词：${outcome.search_queries.join(" / ")}（命中 ${outcome.search_hits ?? 0} 次）`;
    sec.appendChild(q);
  }
  if (Array.isArray(outcome.verified_evidence) && outcome.verified_evidence.length > 0) {
    const ul = document.createElement("ul");
    ul.className = "charkb-rule-list";
    for (const ev of outcome.verified_evidence) {
      const li = document.createElement("li");
      li.textContent = ev;
      ul.appendChild(li);
    }
    sec.appendChild(ul);
  }
  if (data.character) {
    const saved = document.createElement("div");
    saved.className = "charkb-inv-cand";
    const ch = data.character;
    saved.textContent = `关联角色卡片：${ch.name}（${ch.work || "未知作品"} · 状态 ${ch.status}）`;
    sec.appendChild(saved);
  }
  els.charKbInvResult.appendChild(sec);
}

async function runCharKbInvestigate(mode) {
  if (state.charKbInvestigating) return;
  const sha256 = (els.charKbInvSha256 ? els.charKbInvSha256.value : "").trim();
  if (!CHARKB_SHA256_RE.test(sha256)) {
    setCharKbInvError("请输入合法的 64 位小写十六进制 SHA-256。");
    return;
  }
  const recentWorks = splitCommaOrLineList(
    els.charKbInvWorks ? els.charKbInvWorks.value : ""
  );
  const hint = (els.charKbInvHint ? els.charKbInvHint.value : "").trim();

  const reqSeq = ++state.charKbInvReqSeq;
  state.charKbInvestigating = true;
  setCharKbInvError("");
  if (els.charKbInvBtnPreview) els.charKbInvBtnPreview.disabled = true;
  if (els.charKbInvBtnDetective) els.charKbInvBtnDetective.disabled = true;
  if (els.charKbInvResult) {
    els.charKbInvResult.replaceChildren();
    els.charKbInvResult.classList.remove("hidden");
    const loading = document.createElement("div");
    loading.className = "loading-state";
    loading.textContent =
      mode === "detective"
        ? "正在执行多模态特征提取、联网检索与反证核验，请稍候..."
        : "正在运行 WD-Tagger 推理与符号初筛...";
    els.charKbInvResult.appendChild(loading);
  }

  try {
    const res = await apiFetch("/api/character-kb/investigate", {
      method: "POST",
      body: JSON.stringify({
        sha256,
        mode,
        recent_works: recentWorks,
        hint,
      }),
    });
    if (reqSeq !== state.charKbInvReqSeq || !state.charKbInvestigateOpen) {
      return;
    }
    if (res.status === 401) {
      openAuthModal();
      return;
    }
    if (!res.ok || !res.data) {
      if (els.charKbInvResult) els.charKbInvResult.classList.add("hidden");
      setCharKbInvError((res.data && res.data.detail) || "查图请求失败。");
      return;
    }
    renderCharKbInvestigateResult(res.data);
    if (
      mode === "detective" &&
      res.data.outcome &&
      res.data.outcome.status === "saved"
    ) {
      showToast("侦探查证通过并已写入角色知识库！", "success");
      await loadCharacterKb();
    }
  } catch (err) {
    if (reqSeq !== state.charKbInvReqSeq || !state.charKbInvestigateOpen) {
      return;
    }
    if (els.charKbInvResult) els.charKbInvResult.classList.add("hidden");
    setCharKbInvError(`查图失败：${err.message || err}`);
  } finally {
    state.charKbInvestigating = false;
    if (els.charKbInvBtnPreview) els.charKbInvBtnPreview.disabled = false;
    if (els.charKbInvBtnDetective) els.charKbInvBtnDetective.disabled = false;
  }
}

/* ---------- Event Listeners ---------- */

function bindEvents() {
  els.btnTheme.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(current === "dark" ? "light" : "dark");
  });

  if (els.mobileNavBtn && els.appRail) {
    els.mobileNavBtn.addEventListener("click", () => {
      const opened = els.appRail.classList.toggle("open");
      if (els.appRailBackdrop) {
        els.appRailBackdrop.classList.toggle("hidden", !opened);
      }
    });
  }
  if (els.appRailBackdrop) {
    els.appRailBackdrop.addEventListener("click", closeMobileRail);
  }

  els.searchInput.addEventListener("input", () => {
    state.searchQuery = els.searchInput.value.trim();
    els.searchClear.classList.toggle("hidden", !state.searchQuery);
    if (state.settingsSubMode !== "visual" && state.searchQuery) {
      switchSettingsSubMode("visual");
    }
    renderSidebar();
    renderForm();
  });

  els.searchClear.addEventListener("click", () => {
    state.searchQuery = "";
    els.searchInput.value = "";
    els.searchClear.classList.add("hidden");
    renderSidebar();
    renderForm();
  });

  if (els.modeOverview) {
    els.modeOverview.addEventListener("click", () => switchPage("overview"));
  }
  if (els.modeChats) {
    els.modeChats.addEventListener("click", () => {
      if (state.chatReplayRunId) {
        exitChatReplayMode({ targetPage: "chats" });
      } else {
        switchPage("chats");
      }
    });
  }
  if (els.modeEvalReplay) {
    els.modeEvalReplay.addEventListener("click", () => switchPage("eval-replay"));
  }
  if (els.btnChatReplayExit) {
    els.btnChatReplayExit.addEventListener("click", () => {
      exitChatReplayMode({ targetPage: "eval-replay" });
    });
  }
  if (els.btnEvalRefresh) {
    els.btnEvalRefresh.addEventListener("click", () => {
      void loadEvalReplayPage();
    });
  }
  if (els.btnEvalCompare) {
    els.btnEvalCompare.addEventListener("click", () => {
      if (state.evalSelectedRunIds.length !== 2) return;
      state.evalCompareOpen = true;
      renderEvalComparePanel();
    });
  }
  if (els.btnEvalCompareClose) {
    els.btnEvalCompareClose.addEventListener("click", () => {
      state.evalCompareOpen = false;
      renderEvalComparePanel();
    });
  }
  if (els.modePersonas) {
    els.modePersonas.addEventListener("click", () => switchPage("personas"));
    bindReplyRefsEvents();
  }
  if (els.modeModelPresets) {
    els.modeModelPresets.addEventListener("click", () =>
      switchPage("model-presets")
    );
    bindModelPresetsEvents();
  }
  if (els.modeStickers) {
    els.modeStickers.addEventListener("click", () => switchPage("stickers"));
    bindStickerCopilotEvents();
  }
  if (els.modeDiaries) {
    els.modeDiaries.addEventListener("click", () => switchPage("diaries"));
  }
  if (els.modeMemories) {
    els.modeMemories.addEventListener("click", () => switchPage("memories"));
  }
  if (els.modeCharacterKb) {
    els.modeCharacterKb.addEventListener("click", () => switchPage("character-kb"));
  }
  if (els.modeKb) {
    els.modeKb.addEventListener("click", () => switchPage("kb"));
    bindKbEvents();
  }
  if (els.btnCharKbRefresh) {
    els.btnCharKbRefresh.addEventListener("click", () => {
      void loadCharacterKb();
    });
  }
  if (els.btnCharKbCreate) {
    els.btnCharKbCreate.addEventListener("click", () => {
      openCharKbModal("create");
    });
  }
  if (els.btnCharKbInvestigate) {
    els.btnCharKbInvestigate.addEventListener("click", () => {
      openCharKbInvestigateModal();
    });
  }
  if (els.charKbSearch) {
    els.charKbSearch.addEventListener("input", () => {
      state.charKbQuery = els.charKbSearch.value.trim();
      if (state.charKbSearchTimer) {
        window.clearTimeout(state.charKbSearchTimer);
      }
      state.charKbSearchTimer = window.setTimeout(() => {
        state.charKbSearchTimer = null;
        void loadCharacterKb();
      }, 240);
    });
  }
  if (els.charKbStatusTabs) {
    els.charKbStatusTabs.addEventListener("click", (ev) => {
      const btn =
        ev.target instanceof Element
          ? ev.target.closest("[data-charkb-status]")
          : null;
      if (!btn) return;
      const val = btn.getAttribute("data-charkb-status") || "";
      state.charKbStatus = val;
      for (const tab of els.charKbStatusTabs.querySelectorAll(
        "[data-charkb-status]"
      )) {
        const active = (tab.getAttribute("data-charkb-status") || "") === val;
        tab.classList.toggle("active", active);
        tab.setAttribute("aria-selected", String(active));
      }
      void loadCharacterKb();
    });
  }
  if (els.charKbSourceTabs) {
    els.charKbSourceTabs.addEventListener("click", (ev) => {
      const btn =
        ev.target instanceof Element
          ? ev.target.closest("[data-charkb-source]")
          : null;
      if (!btn) return;
      const val = btn.getAttribute("data-charkb-source") || "";
      state.charKbSource = val;
      for (const tab of els.charKbSourceTabs.querySelectorAll(
        "[data-charkb-source]"
      )) {
        const active = (tab.getAttribute("data-charkb-source") || "") === val;
        tab.classList.toggle("active", active);
        tab.setAttribute("aria-selected", String(active));
      }
      void loadCharacterKb();
    });
  }
  if (els.charKbForm) {
    els.charKbForm.addEventListener("submit", handleCharKbSave);
  }
  if (els.charKbModalCancel) {
    els.charKbModalCancel.addEventListener("click", closeCharKbModal);
  }
  if (els.charKbModal) {
    els.charKbModal.addEventListener("click", (ev) => {
      if (ev.target === els.charKbModal) closeCharKbModal();
    });
  }
  if (els.charKbFieldSha256) {
    els.charKbFieldSha256.addEventListener("input", () => {
      renderCharKbAvatarBox(
        els.charKbModalAvatar,
        els.charKbFieldSha256.value,
        (els.charKbFieldName && els.charKbFieldName.value) || "角"
      );
    });
  }
  if (els.charKbFieldName) {
    els.charKbFieldName.addEventListener("input", () => {
      if (
        !els.charKbFieldSha256 ||
        !CHARKB_SHA256_RE.test(els.charKbFieldSha256.value.trim())
      ) {
        renderCharKbAvatarBox(
          els.charKbModalAvatar,
          "",
          els.charKbFieldName.value || "角"
        );
      }
    });
  }
  if (els.charKbInvClose) {
    els.charKbInvClose.addEventListener("click", closeCharKbInvestigateModal);
  }
  if (els.charKbInvModal) {
    els.charKbInvModal.addEventListener("click", (ev) => {
      if (ev.target === els.charKbInvModal) closeCharKbInvestigateModal();
    });
  }
  if (els.charKbInvSha256) {
    els.charKbInvSha256.addEventListener("input", () => {
      renderCharKbAvatarBox(
        els.charKbInvAvatar,
        els.charKbInvSha256.value,
        "查"
      );
    });
  }
  if (els.charKbInvBtnPreview) {
    els.charKbInvBtnPreview.addEventListener("click", () => {
      void runCharKbInvestigate("preview");
    });
  }
  if (els.charKbInvBtnDetective) {
    els.charKbInvBtnDetective.addEventListener("click", () => {
      void runCharKbInvestigate("detective");
    });
  }
  if (els.modeLogs) {
    els.modeLogs.addEventListener("click", () => switchPage("logs"));
  }
  if (els.modeUsage) {
    els.modeUsage.addEventListener("click", () => switchPage("usage"));
  }
  if (els.modeModelCalls) {
    els.modeModelCalls.addEventListener("click", () => switchPage("model-calls"));
  }
  if (els.modeSettings) {
    els.modeSettings.addEventListener("click", () => switchPage("settings"));
  }
  els.modeVisual.addEventListener("click", () => switchSettingsSubMode("visual"));
  els.modeRaw.addEventListener("click", () => switchSettingsSubMode("raw"));

  if (els.mainPane) {
    els.mainPane.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      if (!target) return;
      const jumpBtn = target.closest("[data-jump-settings]");
      if (jumpBtn) {
        openSettingsSection(
          jumpBtn.getAttribute("data-jump-settings") || "",
          jumpBtn.getAttribute("data-focus-field") || ""
        );
        return;
      }
      const navBtn = target.closest("[data-nav-page]");
      if (navBtn) {
        const page = navBtn.getAttribute("data-nav-page");
        if (page) switchPage(page);
      }
    });
  }

  for (const btn of [els.overviewDryRunToggle, els.chatDryRunToggle]) {
    if (btn) {
      btn.addEventListener("click", () => {
        void handleToggleDryRun();
      });
    }
  }
  if (els.chatGroupDryRunToggle) {
    els.chatGroupDryRunToggle.addEventListener("click", () => {
      void handleToggleGroupDryRun();
    });
  }
  if (els.btnOverviewRefresh) {
    els.btnOverviewRefresh.addEventListener("click", () => {
      void loadOverview();
    });
  }
  if (els.btnUsageRefresh) {
    els.btnUsageRefresh.addEventListener("click", () => {
      void loadUsage();
    });
  }
  if (els.usageWindowTabs) {
    els.usageWindowTabs.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-usage-window]") : null;
      if (!btn) return;
      const nextWin = btn.getAttribute("data-usage-window");
      if (!nextWin || nextWin === state.usageWindow) return;
      state.usageWindow = nextWin;
      void loadUsage();
    });
  }
  if (els.usageKindTabs) {
    els.usageKindTabs.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-usage-kind]") : null;
      if (!btn) return;
      const nextKind = btn.getAttribute("data-usage-kind");
      if (!nextKind || nextKind === state.usageKind) return;
      state.usageKind = nextKind;
      void loadUsage();
    });
  }
  if (els.usageAgentTabs) {
    els.usageAgentTabs.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-usage-agent]") : null;
      if (!btn) return;
      const nextAgent = btn.getAttribute("data-usage-agent");
      if (!nextAgent || nextAgent === state.usageAgent) return;
      state.usageAgent = nextAgent;
      void loadUsage();
    });
  }
  if (els.usagePersonaSelect) {
    els.usagePersonaSelect.addEventListener("change", () => {
      const nextPersona = els.usagePersonaSelect.value || "all";
      if (nextPersona === state.usagePersona) return;
      state.usagePersona = nextPersona;
      void loadUsage();
    });
  }
  if (els.usageSessionSelect) {
    els.usageSessionSelect.addEventListener("change", () => {
      const nextSession = els.usageSessionSelect.value || "all";
      if (nextSession === state.usageSession) return;
      state.usageSession = nextSession;
      void loadUsage();
    });
  }
  if (els.usageSubviewTabs) {
    els.usageSubviewTabs.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-usage-subview]") : null;
      if (!btn) return;
      const nextView = btn.getAttribute("data-usage-subview");
      if (!nextView || nextView === state.usageSubview) return;
      state.usageSubview = nextView;
      syncUsageSubviewDom();
    });
  }
  if (els.usageSessionTable) {
    els.usageSessionTable.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const row = target ? target.closest("[data-usage-session-row]") : null;
      if (!row) return;
      const val = row.getAttribute("data-usage-session-row");
      if (!val) return;
      state.usageSession = state.usageSession === val ? "all" : val;
      void loadUsage();
    });
  }
  if (els.usageChartModeTabs) {
    els.usageChartModeTabs.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-usage-chart-mode]") : null;
      if (!btn) return;
      const nextMode = btn.getAttribute("data-usage-chart-mode");
      if (!nextMode || nextMode === state.usageChartMode) return;
      state.usageChartMode = nextMode;
      syncUsageFilterTabsDom();
      if (state.usageData) renderUsageTrendChart(state.usageData);
    });
  }
  const onUsageAgentToggleClick = (ev) => {
    const target = ev.target instanceof Element ? ev.target : null;
    const btn = target ? target.closest("[data-usage-agent-toggle]") : null;
    if (!btn) return;
    const ag = btn.getAttribute("data-usage-agent-toggle");
    if (!ag) return;
    state.usageAgent = state.usageAgent === ag ? "all" : ag;
    void loadUsage();
  };
  if (els.usageAgentDistBar) {
    els.usageAgentDistBar.addEventListener("click", onUsageAgentToggleClick);
  }
  if (els.usageAgentDistLegend) {
    els.usageAgentDistLegend.addEventListener("click", onUsageAgentToggleClick);
  }
  if (els.usagePersonaTable) {
    els.usagePersonaTable.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const row = target ? target.closest("[data-usage-persona-row]") : null;
      if (!row) return;
      const val = row.getAttribute("data-usage-persona-row");
      if (!val) return;
      state.usagePersona = state.usagePersona === val ? "all" : val;
      void loadUsage();
    });
  }
  if (els.usageAgentTable) {
    els.usageAgentTable.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const filterBtn = target ? target.closest("[data-usage-agent-filter]") : null;
      if (filterBtn) {
        const ag = filterBtn.getAttribute("data-usage-agent-filter");
        if (!ag) return;
        state.usageAgent = state.usageAgent === ag ? "all" : ag;
        void loadUsage();
        return;
      }
      const expandEl = target ? target.closest("[data-usage-agent-expand]") : null;
      if (!expandEl) return;
      const ag = expandEl.getAttribute("data-usage-agent-expand");
      if (!ag) return;
      if (state.usageExpandedAgents.has(ag)) {
        state.usageExpandedAgents.delete(ag);
      } else {
        state.usageExpandedAgents.add(ag);
      }
      if (state.usageData) {
        const totals = state.usageData.totals || {};
        const totalTokens = Number(totals.total_tokens || 0);
        const reqCount = Number(totals.request_count || 0);
        renderUsageAgentTable(
          state.usageData,
          totalTokens > 0,
          totalTokens > 0 ? totalTokens : reqCount
        );
      }
    });
  }
  if (els.btnChatsRefresh) {
    els.btnChatsRefresh.addEventListener("click", () => {
      void loadChatSessions({ keepSelection: true });
    });
  }
  for (const [typeKey, btn] of [
    ["all", els.chatTypeAll],
    ["group", els.chatTypeGroup],
    ["private", els.chatTypePrivate],
  ]) {
    if (btn) {
      btn.addEventListener("click", () => {
        if (state.chatTypeFilter === typeKey) return;
        state.chatTypeFilter = typeKey;
        syncChatTypeTabsDom();
        void loadChatSessions({ keepSelection: true });
      });
    }
  }
  if (els.chatSessionSearch) {
    els.chatSessionSearch.addEventListener("input", () => {
      state.chatSessionQuery = els.chatSessionSearch.value.trim();
      if (state.chatSessionSearchTimer) {
        window.clearTimeout(state.chatSessionSearchTimer);
      }
      state.chatSessionSearchTimer = window.setTimeout(() => {
        void loadChatSessions({ keepSelection: true });
      }, 250);
    });
  }
  if (els.chatMobileSessionSelect) {
    els.chatMobileSessionSelect.addEventListener("change", () => {
      const sk = els.chatMobileSessionSelect.value;
      if (sk) selectChatSession(sk);
    });
  }
  if (els.chatAutoRefreshToggle) {
    els.chatAutoRefreshToggle.addEventListener("click", () => {
      state.chatAutoRefresh = !state.chatAutoRefresh;
      saveChatAutoRefreshPref(state.chatAutoRefresh);
      syncChatAutoRefreshButton();
      if (state.chatAutoRefresh) {
        startChatPolling({ immediate: true });
      } else {
        stopChatPolling();
      }
    });
  }
  if (els.chatNewMsgPill) {
    els.chatNewMsgPill.addEventListener("click", () => {
      scrollChatStreamToBottom(true);
      clearChatUnreadNewPill();
    });
  }
  if (els.chatStreamScroll) {
    els.chatStreamScroll.addEventListener(
      "scroll",
      () => {
        if (state.profilePopoverOpen) {
          closeChatMemberPopover();
        }
        if (state.chatUnreadNewCount <= 0) return;
        const distToBottom =
          els.chatStreamScroll.scrollHeight -
          els.chatStreamScroll.scrollTop -
          els.chatStreamScroll.clientHeight;
        if (distToBottom < 40) {
          clearChatUnreadNewPill();
        }
      },
      { passive: true }
    );
  }
  window.addEventListener("resize", () => {
    if (state.profilePopoverOpen) {
      closeChatMemberPopover();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      if (state.activePage === "chats" && state.chatAutoRefresh) {
        startChatPolling({ immediate: true });
      }
      if (state.activePage === "logs" && state.logsAutoRefresh) {
        startLogsPolling();
        void refreshActiveLogsView();
      }
      if (state.activePage === "overview") {
        syncNapcatPolling();
      }
    } else {
      stopChatPolling();
      stopLogsPolling();
      stopNapcatPolling();
    }
  });
  if (els.btnChatMsgsRefresh) {
    els.btnChatMsgsRefresh.addEventListener("click", () => {
      void loadChatMessages({ reset: true });
    });
  }
  if (els.btnChatLoadMore) {
    els.btnChatLoadMore.addEventListener("click", () => {
      void loadChatMessages({ reset: false });
    });
  }
  if (els.chatMsgSearch) {
    els.chatMsgSearch.addEventListener("input", () => {
      state.chatMsgQuery = els.chatMsgSearch.value.trim();
      if (state.chatMsgSearchTimer) {
        window.clearTimeout(state.chatMsgSearchTimer);
      }
      state.chatMsgSearchTimer = window.setTimeout(() => {
        void loadChatMessages({ reset: true });
      }, 250);
    });
  }
  if (els.chatFilterBotOnly) {
    els.chatFilterBotOnly.addEventListener("change", () => {
      state.chatFilterBotOnly = els.chatFilterBotOnly.checked;
      renderChatStream();
    });
  }
  if (els.chatCallFilterChips) {
    els.chatCallFilterChips.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-chat-call-filter]") : null;
      if (!btn) return;
      const next = btn.getAttribute("data-chat-call-filter") || "all";
      if (next === state.chatCallFilter) return;
      state.chatCallFilter = next;
      syncChatCallFilterChipsDom();
      renderChatStream();
    });
  }
  if (els.chatSubviewTabs) {
    els.chatSubviewTabs.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-chat-subview]") : null;
      if (!btn) return;
      const next = btn.getAttribute("data-chat-subview") || "stream";
      if (next !== state.chatSubview) switchChatSubview(next);
    });
  }
  if (els.btnChatBgRefresh) {
    els.btnChatBgRefresh.addEventListener("click", () => {
      void loadChatBgCalls();
    });
  }
  if (els.chatDrawerTabs) {
    els.chatDrawerTabs.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-drawer-tab]") : null;
      if (!btn) return;
      switchChatDrawerTab(btn.getAttribute("data-drawer-tab") || "calls");
    });
  }
  if (els.btnChatTraceExpand) {
    els.btnChatTraceExpand.addEventListener("click", openTraceExpandModal);
  }
  if (els.mcModalClose) {
    els.mcModalClose.addEventListener("click", closeMcModal);
  }
  if (els.mcModal) {
    els.mcModal.addEventListener("click", (ev) => {
      if (ev.target === els.mcModal) closeMcModal();
    });
  }
  if (els.btnMcRefresh) {
    els.btnMcRefresh.addEventListener("click", () => {
      void loadModelCallsPage({ reset: true });
    });
  }
  if (els.btnMcLoadMore) {
    els.btnMcLoadMore.addEventListener("click", () => {
      void loadModelCallsPage({ reset: false });
    });
  }
  if (els.mcScopeTabs) {
    els.mcScopeTabs.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-mc-scope]") : null;
      if (!btn) return;
      const next = btn.getAttribute("data-mc-scope") || "all";
      if (next === state.mcPageScope) return;
      state.mcPageScope = next;
      void loadModelCallsPage({ reset: true });
    });
  }
  if (els.mcSceneFilter) {
    els.mcSceneFilter.addEventListener("change", () => {
      state.mcPageScene = els.mcSceneFilter.value;
      void loadModelCallsPage({ reset: true });
    });
  }
  if (els.mcSessionFilter) {
    els.mcSessionFilter.addEventListener("input", () => {
      state.mcPageSession = els.mcSessionFilter.value.trim();
      if (state.mcPageFilterTimer) window.clearTimeout(state.mcPageFilterTimer);
      state.mcPageFilterTimer = window.setTimeout(() => {
        void loadModelCallsPage({ reset: true });
      }, 250);
    });
  }
  if (els.btnChatDrawerClose) {
    els.btnChatDrawerClose.addEventListener("click", closeChatTraceDrawer);
  }
  if (els.btnChatProfile) {
    els.btnChatProfile.addEventListener("click", () => {
      void openChatProfileDrawer();
    });
  }
  if (els.chatActiveAvatar) {
    els.chatActiveAvatar.addEventListener("click", () => {
      if (state.chatActiveSession) {
        void openChatProfileDrawer();
      }
    });
  }
  document.addEventListener("click", (ev) => {
    if (!state.profilePopoverOpen || !els.chatMemberPopover) return;
    const target = ev.target;
    if (target instanceof Node && els.chatMemberPopover.contains(target)) {
      return;
    }
    closeChatMemberPopover();
  });
  if (els.btnChatCopyTraceId) {
    els.btnChatCopyTraceId.addEventListener("click", () => {
      const tid = String(
        els.btnChatCopyTraceId.dataset.traceId || state.chatSelectedTraceId || ""
      ).trim();
      if (!tid) {
        showToast("当前没有可复制的 Trace ID。", "info");
        return;
      }
      void copyTextToClipboard(tid, "Trace ID").then((ok) => {
        if (!ok) return;
        els.btnChatCopyTraceId.classList.add("is-copied");
        els.btnChatCopyTraceId.textContent = "已复制 Trace ID";
        if (els.btnChatCopyTraceId._copyTimer) {
          clearTimeout(els.btnChatCopyTraceId._copyTimer);
        }
        els.btnChatCopyTraceId._copyTimer = setTimeout(() => {
          els.btnChatCopyTraceId.classList.remove("is-copied");
          els.btnChatCopyTraceId.textContent = "复制 Trace ID";
        }, 1200);
      });
    });
  }
  if (els.btnChatCopyLlmMsgs) {
    els.btnChatCopyLlmMsgs.addEventListener("click", () => {
      const cached = state.chatTracePayloadCache.get(state.chatSelectedTraceId);
      const msgs = cached?.payload?.context?.llm_input_messages;
      if (!Array.isArray(msgs) || msgs.length === 0) {
        showToast("当前 Trace 没有可复制的 LLM Messages。", "info");
        return;
      }
      void copyTextToClipboard(JSON.stringify(msgs, null, 2), " LLM Messages");
    });
  }
  if (els.chatLightboxBackdrop) {
    els.chatLightboxBackdrop.addEventListener("click", closeChatMediaLightbox);
  }
  if (els.chatLightboxClose) {
    els.chatLightboxClose.addEventListener("click", closeChatMediaLightbox);
  }
  initChatColumnResizers();
  if (els.btnMemoriesRefresh) {
    els.btnMemoriesRefresh.addEventListener("click", () => {
      void loadMemories();
    });
  }
  for (const [tabKey, btn] of [
    ["items", els.memoriesTabItems],
    ["groups", els.memoriesTabGroups],
    ["jargon", els.memoriesTabJargon],
    ["users", els.memoriesTabUsers],
  ]) {
    if (btn) {
      btn.addEventListener("click", () => switchMemoriesSubTab(tabKey));
    }
  }
  for (const sel of [
    els.memoryGroupFilter,
    els.memoryUserFilter,
    els.memoryStatusFilter,
    els.memoryKindFilter,
  ]) {
    if (sel) {
      sel.addEventListener("change", () => {
        void loadMemories();
      });
    }
  }
  if (els.memoryQueryFilter) {
    els.memoryQueryFilter.addEventListener("input", scheduleMemoriesFilterRefresh);
  }

  if (els.logsTabRuntime) {
    els.logsTabRuntime.addEventListener("click", () => switchLogsSubTab("runtime"));
  }
  if (els.logsTabTraces) {
    els.logsTabTraces.addEventListener("click", () => switchLogsSubTab("traces"));
  }
  if (els.logsAutoRefresh) {
    els.logsAutoRefresh.addEventListener("change", () => {
      state.logsAutoRefresh = els.logsAutoRefresh.checked;
      if (state.logsAutoRefresh) {
        startLogsPolling();
      } else {
        stopLogsPolling();
      }
    });
  }
  if (els.btnLogsRefresh) {
    els.btnLogsRefresh.addEventListener("click", () => {
      void refreshActiveLogsView();
    });
  }
  if (els.btnLogsClear) {
    els.btnLogsClear.addEventListener("click", () => {
      void handleClearLogs();
    });
  }
  if (els.logsLevelFilter) {
    els.logsLevelFilter.addEventListener("change", () => {
      void loadRuntimeLogs();
    });
  }
  if (els.logsLoggerFilter) {
    els.logsLoggerFilter.addEventListener("input", scheduleLogsFilterRefresh);
  }
  if (els.logsQueryFilter) {
    els.logsQueryFilter.addEventListener("input", scheduleLogsFilterRefresh);
  }
  if (els.tracesSessionFilter) {
    els.tracesSessionFilter.addEventListener("input", scheduleLogsFilterRefresh);
  }
  if (els.tracesReasonFilter) {
    els.tracesReasonFilter.addEventListener("input", scheduleLogsFilterRefresh);
  }
  if (els.tracesQueryFilter) {
    els.tracesQueryFilter.addEventListener("input", scheduleLogsFilterRefresh);
  }
  if (els.tracesOnlyReplied) {
    els.tracesOnlyReplied.addEventListener("change", () => {
      void loadTraces();
    });
  }
  if (els.tracesOnlyErrors) {
    els.tracesOnlyErrors.addEventListener("change", () => {
      void loadTraces();
    });
  }

  if (els.btnDiaryRefresh) {
    els.btnDiaryRefresh.addEventListener("click", () => {
      void loadDiaries(state.selectedDiaryDate);
    });
  }
  if (els.btnDiaryGenerate) {
    els.btnDiaryGenerate.addEventListener("click", () => {
      void handleGenerateDiary();
    });
  }

  if (els.btnStickerTabLibrary) {
    els.btnStickerTabLibrary.addEventListener("click", () => {
      setStickerSubTab("library");
    });
  }
  if (els.btnStickerTabHot) {
    els.btnStickerTabHot.addEventListener("click", () => {
      setStickerSubTab("hot");
    });
  }
  if (els.stickerHotGroupFilter) {
    els.stickerHotGroupFilter.addEventListener("change", () => {
      state.stickerHotGroupId = els.stickerHotGroupFilter.value;
      void loadHotStickers();
    });
  }
  if (els.stickerHotStatusPills) {
    els.stickerHotStatusPills.addEventListener("click", (ev) => {
      const btn = ev.target?.closest?.("[data-hot-status]");
      if (!btn) return;
      const nextStatus = btn.dataset.hotStatus || "all";
      if (state.stickerHotStatus === nextStatus) return;
      state.stickerHotStatus = nextStatus;
      void loadHotStickers();
    });
  }
  if (els.stickerHotSortSelect) {
    els.stickerHotSortSelect.addEventListener("change", () => {
      state.stickerHotSort = els.stickerHotSortSelect.value || "seen";
      void loadHotStickers();
    });
  }
  if (els.btnStickerHotRefresh) {
    els.btnStickerHotRefresh.addEventListener("click", () => {
      void loadHotStickers();
    });
  }
  if (els.btnStickerHotLoadMore) {
    els.btnStickerHotLoadMore.addEventListener("click", () => {
      appendMoreHotStickers();
    });
  }
  if (els.btnStickerImportToggle) {
    els.btnStickerImportToggle.addEventListener("click", () => {
      const nextOpen = !state.stickerImportDrawerOpen;
      if (nextOpen && state.stickerActiveTab !== "library") {
        setStickerSubTab("library");
      }
      setStickerImportDrawerOpen(nextOpen);
      if (nextOpen && els.stickerPackDir) {
        els.stickerPackDir.focus();
      }
    });
  }

  if (els.stickerCategoryFilter) {
    els.stickerCategoryFilter.addEventListener("change", () => {
      state.stickerCategory = els.stickerCategoryFilter.value;
      syncStickerFilterActionButtons();
      void loadStickers();
    });
  }
  if (els.stickerSourceFilter) {
    els.stickerSourceFilter.addEventListener("change", () => {
      state.stickerSource = els.stickerSourceFilter.value;
      syncStickerFilterActionButtons();
      void loadStickers();
    });
  }
  if (els.stickerSearchInput) {
    els.stickerSearchInput.addEventListener("input", () => {
      state.stickerSearch = els.stickerSearchInput.value.trim();
      syncStickerFilterActionButtons();
      if (state.stickerSearchTimer !== null) {
        window.clearTimeout(state.stickerSearchTimer);
      }
      state.stickerSearchTimer = window.setTimeout(() => {
        void loadStickers();
      }, 250);
    });
  }
  if (els.stickerIncludeDisabled) {
    els.stickerIncludeDisabled.addEventListener("change", () => {
      state.stickerIncludeDisabled = els.stickerIncludeDisabled.checked;
      syncStickerFilterActionButtons();
      void loadStickers();
    });
  }
  if (els.btnStickerBatchMode) {
    els.btnStickerBatchMode.addEventListener("click", () => {
      const active = state.stickerBatchMode || state.stickerSelectedIds.size > 0;
      setStickerBatchMode(!active);
    });
  }
  if (els.btnStickerBatchCancel) {
    els.btnStickerBatchCancel.addEventListener("click", () => {
      setStickerBatchMode(false);
    });
  }
  if (els.btnStickerSelectAll) {
    els.btnStickerSelectAll.addEventListener("click", () => {
      const limit = Math.min(state.stickers.length, state.stickerRenderedCount);
      for (let i = 0; i < limit; i += 1) {
        state.stickerSelectedIds.add(state.stickers[i].id);
      }
      if (limit > 0) {
        state.stickerLastSelectedId = state.stickers[limit - 1].id;
      }
      _syncAllRenderedStickerSelectionDom();
      syncStickerBatchBarDom();
    });
  }
  if (els.btnStickerDeselectAll) {
    els.btnStickerDeselectAll.addEventListener("click", () => {
      state.stickerSelectedIds.clear();
      state.stickerLastSelectedId = null;
      _syncAllRenderedStickerSelectionDom();
      syncStickerBatchBarDom();
    });
  }
  if (els.btnStickerBatchPin) {
    els.btnStickerBatchPin.addEventListener("click", () => {
      void handleBatchUpdateStickers({ pinned: true, label: "批量锁定" });
    });
  }
  if (els.btnStickerBatchUnpin) {
    els.btnStickerBatchUnpin.addEventListener("click", () => {
      void handleBatchUpdateStickers({ pinned: false, label: "取消锁定" });
    });
  }
  if (els.btnStickerBatchEnable) {
    els.btnStickerBatchEnable.addEventListener("click", () => {
      void handleBatchUpdateStickers({ enabled: true, label: "批量启用" });
    });
  }
  if (els.btnStickerBatchDisable) {
    els.btnStickerBatchDisable.addEventListener("click", () => {
      void handleBatchUpdateStickers({ enabled: false, label: "批量禁用" });
    });
  }
  if (els.btnStickerBatchDelete) {
    els.btnStickerBatchDelete.addEventListener("click", () => {
      void handleBatchDeleteStickers();
    });
  }
  if (els.btnStickerLoadMore) {
    els.btnStickerLoadMore.addEventListener("click", () => {
      appendMoreStickers();
    });
  }
  if (els.btnStickerImport) {
    els.btnStickerImport.addEventListener("click", () => {
      void handleImportStickerPack();
    });
  }
  if (els.btnStickerSyncQq) {
    els.btnStickerSyncQq.addEventListener("click", () => {
      void handleSyncQqStickers();
    });
  }
  if (els.stickerModal) {
    els.stickerModalCancel.addEventListener("click", closeStickerModal);
    els.stickerForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      void handleSaveSticker();
    });
    els.stickerModal.addEventListener("click", (ev) => {
      if (ev.target === els.stickerModal) {
        closeStickerModal();
      }
    });
  }

  if (els.speakerSyspromptEditor) {
    els.speakerSyspromptEditor.addEventListener("input", () => {
      renderSpeakerSystemPromptCard();
    });
  }

  if (els.btnSpeakerSyspromptSave) {
    els.btnSpeakerSyspromptSave.addEventListener("click", () => {
      void saveSpeakerSystemPrompt();
    });
  }

  if (els.btnSpeakerSyspromptReset) {
    els.btnSpeakerSyspromptReset.addEventListener("click", () => {
      void resetSpeakerSystemPrompt();
    });
  }

  if (els.btnPersonaNew) {
    els.btnPersonaNew.addEventListener("click", () => {
      openPersonaModal({ mode: "create" });
    });
  }

  if (els.btnPersonaImport && els.personaImportFile) {
    els.btnPersonaImport.addEventListener("click", () => {
      els.personaImportFile.value = "";
      els.personaImportFile.click();
    });
    els.personaImportFile.addEventListener("change", () => {
      const file = els.personaImportFile.files?.[0];
      if (file) {
        void handleImportPersonaFile(file);
      }
    });
  }

  if (els.bindingForm) {
    els.bindingForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      void handleBindPersona();
    });
  }

  if (els.personaModal) {
    els.personaFieldPrompt.addEventListener("input", () => {
      updatePersonaPromptCount();
      setPersonaModalError("");
    });
    els.personaFieldId.addEventListener("input", () => {
      setPersonaModalError("");
    });
    els.btnAddDialogPair.addEventListener("click", () => {
      if (!state.personaModal) return;
      state.personaModal.pairs.push({ user: "", assistant: "" });
      setPersonaModalError("");
      renderPersonaDialogPairs();
    });
    els.personaModalCancel.addEventListener("click", closePersonaModal);
    els.personaForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      void handleSavePersona();
    });
    els.personaModal.addEventListener("click", (ev) => {
      if (ev.target === els.personaModal) {
        closePersonaModal();
      }
    });
  }

  els.btnDefaults.addEventListener("click", () => {
    void handleLoadDefaults();
  });

  els.btnReload.addEventListener("click", async () => {
    const ok = await ensureSchemaAndConfigLoaded({ force: true });
    if (ok) {
      showToast("已从磁盘重新加载配置。", "info");
    }
  });

  els.btnSave.addEventListener("click", () => {
    void handleSave();
  });

  els.btnAuth.addEventListener("click", () => {
    openAuthModal();
  });

  els.btnRawFormat.addEventListener("click", () => {
    const parsed = parseRawEditorJson();
    if (!parsed.ok) {
      setRawError(`JSON 格式无效，无法格式化：${parsed.error}`);
      return;
    }
    setRawError("");
    els.rawEditor.value = JSON.stringify(parsed.value, null, 2);
  });

  els.btnRawValidate.addEventListener("click", () => {
    void handleValidateRaw();
  });

  els.rawEditor.addEventListener("input", () => {
    const parsed = parseRawEditorJson();
    if (!parsed.ok) {
      setRawError(`JSON 语法错误：${parsed.error}`);
    } else {
      setRawError("");
      state.draftConfig = parsed.value;
    }
    recomputeDirty();
  });

  els.authToggle.addEventListener("click", () => {
    const showing = els.authInput.type === "text";
    els.authInput.type = showing ? "password" : "text";
    els.authToggle.textContent = showing ? "显示" : "隐藏";
    els.authToggle.setAttribute("aria-label", showing ? "显示令牌" : "隐藏令牌");
  });

  els.authClearBtn.addEventListener("click", () => {
    stopAllPolling();
    setAuthToken("");
    els.authInput.value = "";
    els.authClearBtn.classList.add("hidden");
    showToast("已清除本地保存的访问令牌。", "info");
  });

  els.authForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const token = els.authInput.value.trim();
    if (!token) return;
    setAuthToken(token);
    els.authError.classList.add("hidden");
    try {
      await loadMeta();
    } catch (err) {
      openAuthModal(
        `验证失败：${err instanceof Error ? err.message : String(err)}`
      );
      return;
    }
    if (state.meta?.auth_required && state.meta?.authenticated === false) {
      openAuthModal("令牌无效或已过期，请重试。");
      return;
    }
    if (state.meta?.config_corrupted) {
      state.activePage = "settings";
      syncPageHash("settings", { replace: true });
      applyPageDom();
      const ok = await ensureSchemaAndConfigLoaded({ force: true });
      if (!ok) return;
      closeAuthModal();
      showToast("身份验证成功。", "success");
      return;
    }
    if (state.meta) {
      if (state.activePage === "settings") {
        const ok = await loadPageData("settings", { forceConfig: true });
        if (!ok) return;
        closeAuthModal();
      } else {
        closeAuthModal();
        await loadPageData(state.activePage, { afterAuth: true });
        if (isAuthModalOpen()) return;
      }
      showToast("身份验证成功。", "success");
    }
  });

  if (els.promptModal) {
    els.promptModalTextarea.addEventListener("input", updatePromptModalCount);
    els.promptModalReset.addEventListener("click", () => {
      if (!state.promptModal || state.promptModal.defaultVal === undefined) return;
      const def = state.promptModal.defaultVal;
      els.promptModalTextarea.value = def == null ? "" : String(def);
      updatePromptModalCount();
      els.promptModalTextarea.focus();
    });
    els.promptModalCancel.addEventListener("click", closePromptModal);
    els.promptModalConfirm.addEventListener("click", confirmPromptModal);
    els.promptModal.addEventListener("click", (ev) => {
      if (ev.target === els.promptModal) {
        closePromptModal();
      }
    });
  }

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && state.mcModalOpen) {
      ev.preventDefault();
      closeMcModal();
      return;
    }
    if (ev.key === "Escape" && sessionPolicyState.open) {
      ev.preventDefault();
      closeSessionPolicyModal();
      return;
    }
    if (ev.key === "Escape" && bgTraceState.open) {
      ev.preventDefault();
      closeBgTraceModal();
      return;
    }
    if (
      ev.key === "Escape" &&
      els.chatMediaLightbox &&
      !els.chatMediaLightbox.classList.contains("hidden")
    ) {
      ev.preventDefault();
      closeChatMediaLightbox();
      return;
    }
    if (
      (ev.key === "ArrowUp" || ev.key === "ArrowDown") &&
      state.activePage === "chats" &&
      state.chatSubview === "stream" &&
      (!state.mcModalOpen || state.mcModalSource === "trace") &&
      (!els.chatMediaLightbox || els.chatMediaLightbox.classList.contains("hidden")) &&
      !state.promptModal &&
      !state.personaModal &&
      !state.stickerModal &&
      document.activeElement?.tagName !== "INPUT" &&
      document.activeElement?.tagName !== "TEXTAREA" &&
      document.activeElement?.tagName !== "SELECT" &&
      !(document.activeElement && document.activeElement.isContentEditable)
    ) {
      if (stepChatTraceByKey(ev.key === "ArrowUp" ? -1 : 1)) {
        ev.preventDefault();
        return;
      }
    }
    if (ev.key === "Escape" && state.stickerModal) {
      ev.preventDefault();
      closeStickerModal();
      return;
    }
    if (ev.key === "Escape" && state.personaModal) {
      ev.preventDefault();
      closePersonaModal();
      return;
    }
    if (ev.key === "Escape" && replyRefsState.modalOpen) {
      ev.preventDefault();
      closeReplyRefModal();
      return;
    }
    if (ev.key === "Escape" && modelPresetsState.modalOpen) {
      ev.preventDefault();
      closeModelPresetModal();
      return;
    }
    if (ev.key === "Escape" && state.charKbModal) {
      ev.preventDefault();
      closeCharKbModal();
      return;
    }
    if (ev.key === "Escape" && state.charKbInvestigateOpen) {
      ev.preventDefault();
      closeCharKbInvestigateModal();
      return;
    }
    if (ev.key === "Escape" && state.promptModal) {
      ev.preventDefault();
      closePromptModal();
      return;
    }
    if (ev.key === "Escape" && els.appRail?.classList.contains("open")) {
      ev.preventDefault();
      closeMobileRail();
      return;
    }
    if (ev.key === "Escape" && state.profilePopoverOpen) {
      ev.preventDefault();
      closeChatMemberPopover();
      return;
    }
    if (
      ev.key === "Escape" &&
      state.activePage === "chats" &&
      (state.chatSelectedTraceId ||
        (state.chatDrawerMode === "profile" &&
          els.chatTraceDrawer &&
          !els.chatTraceDrawer.classList.contains("collapsed")))
    ) {
      ev.preventDefault();
      closeChatTraceDrawer();
      return;
    }
    if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "s") {
      ev.preventDefault();
      if (state.stickerModal) {
        void handleSaveSticker();
        return;
      }
      if (state.personaModal) {
        void handleSavePersona();
        return;
      }
      if (state.activePage !== "settings") {
        return;
      }
      if (state.promptModal) {
        confirmPromptModal();
      }
      void handleSave();
    } else if (
      ev.key === "/" &&
      !state.promptModal &&
      !state.personaModal &&
      !state.stickerModal &&
      state.activePage === "settings" &&
      document.activeElement?.tagName !== "INPUT" &&
      document.activeElement?.tagName !== "TEXTAREA" &&
      document.activeElement?.tagName !== "SELECT"
    ) {
      ev.preventDefault();
      els.searchInput.focus();
    }
  });

  window.addEventListener("hashchange", handleHashChange);
  window.addEventListener("popstate", handleHashChange);

  window.addEventListener("beforeunload", (ev) => {
    if (state.dirty) {
      ev.preventDefault();
      ev.returnValue = "";
    }
  });
}

/* ---------- Bootstrap ---------- */

function syncSettingsTopbarHeight() {
  if (!els.settingsTopbar) return;
  const height = els.settingsTopbar.getBoundingClientRect().height;
  if (height > 0) {
    document.documentElement.style.setProperty(
      "--settings-topbar-height",
      `${height}px`
    );
  }
}

function observeSettingsTopbarHeight() {
  syncSettingsTopbarHeight();
  if (typeof ResizeObserver !== "undefined" && els.settingsTopbar) {
    const observer = new ResizeObserver(() => {
      window.requestAnimationFrame(syncSettingsTopbarHeight);
    });
    observer.observe(els.settingsTopbar);
  }
  window.addEventListener("resize", syncSettingsTopbarHeight);
}

async function bootstrap() {
  initElements();
  if (typeof bindSessionPolicyEvents === "function") {
    bindSessionPolicyEvents();
  }
  state.chatAutoRefresh = loadChatAutoRefreshPref();
  syncChatAutoRefreshButton();
  if (
    typeof window !== "undefined" &&
    window.location &&
    typeof parsePageFromHash === "function"
  ) {
    const rawHash = window.location.hash || "";
    const initialPage = parsePageFromHash(rawHash);
    state.activePage = initialPage;
    if (
      typeof isExplicitInvalidPageHash === "function" &&
      isExplicitInvalidPageHash(rawHash) &&
      typeof syncPageHash === "function"
    ) {
      syncPageHash(initialPage, { replace: true });
    }
  }
  applyPageDom();
  observeSettingsTopbarHeight();
  initTheme();
  bindEvents();
  try {
    const bootPageAtStart = state.activePage;
    const overviewPromise =
      state.activePage === "overview"
        ? apiFetch("/api/overview").catch((err) => ({ __error: err }))
        : null;
    const chatsPrefetchPromise =
      state.activePage === "chats" && typeof buildChatSessionsParams === "function"
        ? apiFetch(`/api/chats?${buildChatSessionsParams().toString()}`).catch(
            (err) => ({ __error: err })
          )
        : null;
    const dryRunPrefetchPromise =
      state.activePage === "chats" && !state.dryRunLoaded
        ? apiFetch("/api/napcat/dry-run").catch((err) => ({ __error: err }))
        : null;
    const diariesPrefetchPromise =
      state.activePage === "diaries"
        ? apiFetch("/api/diaries?limit=30&include_latest=1").catch((err) => ({
            __error: err,
          }))
        : null;
    const stickersPrefetchFilterKey =
      state.activePage === "stickers" &&
      typeof getStickerFilterKey === "function"
        ? getStickerFilterKey()
        : "";
    const stickersPrefetchLoadSeq = state.stickerLoadSeq || 0;
    const stickersPrefetchPromise =
      state.activePage === "stickers"
        ? apiFetch("/api/stickers?include_disabled=true")
            .then((res) => ({
              ...res,
              __stickerFilterKey: stickersPrefetchFilterKey,
              __stickerLoadSeq: stickersPrefetchLoadSeq,
            }))
            .catch((err) => ({
              __error: err,
              __stickerFilterKey: stickersPrefetchFilterKey,
              __stickerLoadSeq: stickersPrefetchLoadSeq,
            }))
        : null;
    const memoriesPrefetchPromise =
      state.activePage === "memories"
        ? apiFetch("/api/memories?limit=100&status=active").catch((err) => ({
            __error: err,
          }))
        : null;
    const usagePrefetchPromise =
      state.activePage === "usage"
        ? apiFetch(
            "/api/usage?window=today&kind=all&agent=all&persona=all&session=all"
          ).catch((err) => ({ __error: err }))
        : null;
    await loadMeta();
    if (
      state.meta.auth_required &&
      (!getAuthToken() || state.meta.authenticated === false)
    ) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return;
    }
    if (state.meta.config_corrupted) {
      state.activePage = "settings";
      if (typeof syncPageHash === "function") {
        syncPageHash("settings", { replace: true });
      }
      applyPageDom();
      await ensureSchemaAndConfigLoaded({ force: true });
      return;
    }
    if (state.activePage !== bootPageAtStart) {
      return;
    }
    if (state.activePage === "overview") {
      const overviewRes = overviewPromise
        ? await overviewPromise
        : await apiFetch("/api/overview");
      if (overviewRes && overviewRes.__error) {
        showToast(
          `加载系统概览失败：${
            overviewRes.__error instanceof Error
              ? overviewRes.__error.message
              : String(overviewRes.__error)
          }`,
          "danger"
        );
      } else {
        applyOverviewResponse(overviewRes, { silentAuth: false });
      }
    } else if (state.activePage === "chats" && typeof loadPageData === "function") {
      const [prefetchedDryRunRes, prefetchedChatsRes] = await Promise.all([
        dryRunPrefetchPromise || Promise.resolve(null),
        chatsPrefetchPromise || Promise.resolve(null),
      ]);
      await loadPageData("chats", {
        prefetchedChatsRes,
        prefetchedDryRunRes,
      });
    } else if (typeof loadPageData === "function") {
      const pagePrefetch =
        state.activePage === "diaries"
          ? diariesPrefetchPromise
          : state.activePage === "stickers"
            ? stickersPrefetchPromise
            : state.activePage === "memories"
              ? memoriesPrefetchPromise
              : state.activePage === "usage"
                ? usagePrefetchPromise
                : null;
      const prefetchedRes = pagePrefetch ? await pagePrefetch : null;
      await loadPageData(state.activePage, { prefetchedRes });
    } else if (state.activePage === "settings") {
      await ensureSchemaAndConfigLoaded();
    }
  } catch (err) {
    els.formRoot.textContent = "";
    const box = document.createElement("div");
    box.className = "banner banner-danger";
    box.textContent = `无法连接到 Spectra-bot 配置台：${
      err instanceof Error ? err.message : String(err)
    }`;
    els.formRoot.appendChild(box);
  }
}

// ---------------------------------------------------------------------------
// Knowledge Base (PR2) minimal management UI
// ---------------------------------------------------------------------------
let _kbSubTab = "entities";
let _kbEventsBound = false;

function _kbEl(id) {
  return document.getElementById(id);
}

function bindKbEvents() {
  if (_kbEventsBound) return;
  _kbEventsBound = true;
  const tabEnt = _kbEl("kb-tab-entities");
  const tabVet = _kbEl("kb-tab-vetoes");
  if (tabEnt) tabEnt.addEventListener("click", () => setKbSubTab("entities"));
  if (tabVet) tabVet.addEventListener("click", () => setKbSubTab("vetoes"));
  const btnRefresh = _kbEl("btn-kb-refresh");
  if (btnRefresh) btnRefresh.addEventListener("click", () => void loadKbPage());
  const btnNew = _kbEl("btn-kb-new");
  if (btnNew) btnNew.addEventListener("click", () => openKbEditor(null));
  const btnSave = _kbEl("btn-kb-save");
  if (btnSave) btnSave.addEventListener("click", () => void saveKbEditor());
  const btnCancel = _kbEl("btn-kb-cancel");
  if (btnCancel) btnCancel.addEventListener("click", closeKbEditor);
  for (const id of ["kb-search-input", "kb-scope-filter", "kb-basis-filter", "kb-verified-filter"]) {
    const el = _kbEl(id);
    if (el) el.addEventListener("change", () => void loadKbEntities());
    if (el && id === "kb-search-input") {
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter") void loadKbEntities();
      });
    }
  }
  const vetoSearch = _kbEl("kb-veto-search");
  if (vetoSearch) {
    vetoSearch.addEventListener("change", () => void loadKbVetoes());
    vetoSearch.addEventListener("keydown", (e) => {
      if (e.key === "Enter") void loadKbVetoes();
    });
  }
}

function setKbSubTab(tab) {
  _kbSubTab = tab === "vetoes" ? "vetoes" : "entities";
  const isEnt = _kbSubTab === "entities";
  const tabEnt = _kbEl("kb-tab-entities");
  const tabVet = _kbEl("kb-tab-vetoes");
  const paneEnt = _kbEl("kb-entities-pane");
  const paneVet = _kbEl("kb-vetoes-pane");
  if (tabEnt) {
    tabEnt.classList.toggle("active", isEnt);
    tabEnt.setAttribute("aria-selected", String(isEnt));
  }
  if (tabVet) {
    tabVet.classList.toggle("active", !isEnt);
    tabVet.setAttribute("aria-selected", String(!isEnt));
  }
  if (paneEnt) paneEnt.classList.toggle("hidden", !isEnt);
  if (paneVet) paneVet.classList.toggle("hidden", isEnt);
  void loadKbPage();
}

function openKbEditor(entity) {
  const panel = _kbEl("kb-editor-panel");
  if (!panel) return;
  _kbEl("kb-editor-title").textContent = entity ? `编辑知识卡片 #${entity.id}` : "新建知识卡片";
  _kbEl("kb-edit-id").value = entity ? String(entity.id) : "";
  _kbEl("kb-edit-name").value = entity ? entity.name || "" : "";
  _kbEl("kb-edit-scope").value = entity ? entity.scope || "global" : "global";
  _kbEl("kb-edit-aliases").value = entity && Array.isArray(entity.aliases) ? entity.aliases.join(", ") : "";
  _kbEl("kb-edit-card").value = entity ? entity.card || "" : "";
  panel.classList.remove("hidden");
}

function closeKbEditor() {
  const panel = _kbEl("kb-editor-panel");
  if (panel) panel.classList.add("hidden");
}

async function saveKbEditor() {
  const idStr = (_kbEl("kb-edit-id")?.value || "").trim();
  const nameInput = _kbEl("kb-edit-name");
  const cardInput = _kbEl("kb-edit-card");
  const payload = {
    name: (nameInput?.value || "").trim(),
    scope: (_kbEl("kb-edit-scope")?.value || "global").trim(),
    aliases: (_kbEl("kb-edit-aliases")?.value || "").trim(),
    card: (cardInput?.value || "").trim(),
  };
  if (!payload.name) {
    showToast("请填写词条名称。", "warning");
    if (nameInput) nameInput.focus();
    return;
  }
  if (!payload.card) {
    showToast("请填写释义正文。", "warning");
    if (cardInput) cardInput.focus();
    return;
  }
  const path = idStr ? `/api/kb/entities/${encodeURIComponent(idStr)}` : "/api/kb/entities";
  const method = idStr ? "PUT" : "POST";
  const res = await apiFetch(path, { method, body: JSON.stringify(payload) });
  if (res && res.status === 401) {
    stopAllPolling();
    openAuthModal("访问令牌无效或已过期，请重新验证。");
    return;
  }
  if (res && res.ok) {
    closeKbEditor();
    await loadKbEntities();
  } else {
    showToast((res && res.data && res.data.detail) || "保存知识卡片失败。", "danger");
  }
}

async function loadKbPage() {
  if (_kbSubTab === "vetoes") {
    await loadKbVetoes();
  } else {
    await loadKbEntities();
  }
}

async function loadKbEntities() {
  const root = _kbEl("kb-entities-list");
  if (!root) return;
  const params = new URLSearchParams();
  const q = (_kbEl("kb-search-input")?.value || "").trim();
  const scope = (_kbEl("kb-scope-filter")?.value || "").trim();
  const basis = (_kbEl("kb-basis-filter")?.value || "").trim();
  const verified = (_kbEl("kb-verified-filter")?.value || "").trim();
  if (q) params.set("q", q);
  if (scope) params.set("scope", scope);
  if (basis) params.set("basis", basis);
  if (verified) params.set("verified", verified);
  const res = await apiFetch(`/api/kb/entities?${params.toString()}`);
  if (res && res.status === 401) {
    stopAllPolling();
    openAuthModal("访问令牌无效或已过期，请重新验证。");
    return;
  }
  if (!res || !res.ok || !res.data) {
    root.textContent = "加载知识库失败。";
    return;
  }
  const data = res.data;
  const scopeSel = _kbEl("kb-scope-filter");
  if (scopeSel && Array.isArray(data.scopes)) {
    const prev = scopeSel.value;
    scopeSel.textContent = "";
    const optAll = document.createElement("option");
    optAll.value = "";
    optAll.textContent = "全部作用域";
    scopeSel.appendChild(optAll);
    for (const sc of data.scopes) {
      const opt = document.createElement("option");
      opt.value = sc;
      opt.textContent = sc === "global" ? "global (全局)" : sc;
      scopeSel.appendChild(opt);
    }
    scopeSel.value = prev;
  }
  root.textContent = "";
  const items = Array.isArray(data.entities) ? data.entities : [];
  if (items.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-search";
    empty.textContent = "暂无知识卡片。";
    root.appendChild(empty);
    return;
  }
  for (const ent of items) {
    const card = document.createElement("div");
    card.className = "memory-card";
    const head = document.createElement("div");
    head.style.cssText = "display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;";
    const title = document.createElement("strong");
    title.textContent = `${ent.name} [${ent.scope}]`;
    const badges = document.createElement("span");
    badges.className = "pill";
    badges.textContent = `${ent.basis} · ${ent.verified ? "已核实" : "候选"}`;
    const left = document.createElement("div");
    left.style.cssText = "display:flex;align-items:center;gap:8px;";
    left.appendChild(title);
    left.appendChild(badges);
    const actions = document.createElement("div");
    actions.style.cssText = "display:flex;gap:6px;";
    const btnEdit = document.createElement("button");
    btnEdit.className = "btn btn-secondary btn-sm";
    btnEdit.type = "button";
    btnEdit.textContent = "编辑";
    btnEdit.addEventListener("click", () => openKbEditor(ent));
    actions.appendChild(btnEdit);
    if (!ent.verified) {
      const btnVer = document.createElement("button");
      btnVer.className = "btn btn-primary btn-sm";
      btnVer.type = "button";
      btnVer.textContent = "核实";
      btnVer.addEventListener("click", async () => {
        const r = await apiFetch(`/api/kb/entities/${ent.id}/verify`, { method: "POST" });
        if (r && r.status === 401) {
          stopAllPolling();
          openAuthModal("访问令牌无效或已过期，请重新验证。");
          return;
        }
        if (r && r.ok) {
          await loadKbEntities();
        } else {
          showToast((r && r.data && r.data.detail) || "核实知识卡片失败。", "danger");
        }
      });
      actions.appendChild(btnVer);
    }
    const btnDel = document.createElement("button");
    btnDel.className = "btn btn-danger btn-sm";
    btnDel.type = "button";
    btnDel.textContent = "删除(Veto)";
    btnDel.addEventListener("click", async () => {
      const r = await apiFetch(`/api/kb/entities/${ent.id}`, { method: "DELETE" });
      if (r && r.status === 401) {
        stopAllPolling();
        openAuthModal("访问令牌无效或已过期，请重新验证。");
        return;
      }
      if (r && r.ok) {
        await loadKbEntities();
      } else {
        showToast((r && r.data && r.data.detail) || "删除知识卡片失败。", "danger");
      }
    });
    actions.appendChild(btnDel);
    head.appendChild(left);
    head.appendChild(actions);
    const body = document.createElement("p");
    body.style.margin = "8px 0 4px";
    body.textContent = ent.card || "";
    const meta = document.createElement("div");
    meta.style.cssText = "font-size:12px;opacity:0.75;";
    meta.textContent = `别名：${(ent.aliases || []).join("、") || "无"}`;
    card.appendChild(head);
    card.appendChild(body);
    card.appendChild(meta);
    root.appendChild(card);
  }
}

async function loadKbVetoes() {
  const root = _kbEl("kb-vetoes-list");
  if (!root) return;
  const q = (_kbEl("kb-veto-search")?.value || "").trim();
  const params = new URLSearchParams();
  if (q) params.set("q", q);
  const res = await apiFetch(`/api/kb/vetoes?${params.toString()}`);
  if (res && res.status === 401) {
    stopAllPolling();
    openAuthModal("访问令牌无效或已过期，请重新验证。");
    return;
  }
  if (!res || !res.ok || !res.data) {
    root.textContent = "加载屏蔽列表失败。";
    return;
  }
  const data = res.data;
  root.textContent = "";
  const vetoes = Array.isArray(data.vetoes) ? data.vetoes : [];
  if (vetoes.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-search";
    empty.textContent = "暂无已屏蔽词条。";
    root.appendChild(empty);
    return;
  }
  for (const v of vetoes) {
    const row = document.createElement("div");
    row.className = "memory-card";
    row.style.cssText = "display:flex;justify-content:space-between;align-items:center;";
    const label = document.createElement("span");
    label.textContent = `${v.term_norm}  (${v.group_id === "*" ? "全局 *" : v.group_id})`;
    const btnUndo = document.createElement("button");
    btnUndo.className = "btn btn-secondary btn-sm";
    btnUndo.type = "button";
    btnUndo.textContent = "取消屏蔽";
    btnUndo.addEventListener("click", async () => {
      const r = await apiFetch(`/api/kb/vetoes/${v.id}`, { method: "DELETE" });
      if (r && r.status === 401) {
        stopAllPolling();
        openAuthModal("访问令牌无效或已过期，请重新验证。");
        return;
      }
      if (r && r.ok) {
        await loadKbVetoes();
      } else {
        showToast((r && r.data && r.data.detail) || "取消屏蔽失败。", "danger");
      }
    });
    row.appendChild(label);
    row.appendChild(btnUndo);
    root.appendChild(row);
  }
}

// =========================================================================
// Eval Replay Lab & Read-Only Chatroom Reuse (PR #92)
// =========================================================================

function appendReplayRunIdParam(params) {
  const rid = String(state.chatReplayRunId || "").trim();
  if (rid && params instanceof URLSearchParams) {
    params.set("run_id", rid);
  }
  return params;
}

function withReplayRunIdUrl(url) {
  const rid = String(state.chatReplayRunId || "").trim();
  if (!rid) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}run_id=${encodeURIComponent(rid)}`;
}

function formatEvalEpochShort(ts) {
  const n = Number(ts);
  if (!Number.isFinite(n) || n <= 0) return "--";
  const d = new Date(n * 1000);
  const pad = (x) => String(x).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function formatEvalStatusLabel(status) {
  const s = String(status || "").toLowerCase();
  if (s === "completed") return { text: "已完成", cls: "is-completed" };
  if (s === "running") return { text: "运行中", cls: "is-running" };
  if (s === "failed") return { text: "失败", cls: "is-failed" };
  if (s === "cancelled") return { text: "已取消", cls: "is-cancelled" };
  return { text: s || "未知", cls: "" };
}

function syncChatReplayBannerDom() {
  const isReplay = Boolean(state.chatReplayRunId);
  if (els.chatReplayBanner) {
    els.chatReplayBanner.classList.toggle("hidden", !isReplay);
  }
  if (els.chatReplayBannerMeta) {
    if (isReplay) {
      const meta = state.chatReplayRunMeta || {};
      const ds = String(meta.dataset_id || "--");
      const replies =
        meta.kpis && Number.isFinite(Number(meta.kpis.total_replies))
          ? `${meta.kpis.total_replies} 条回复`
          : "回放中";
      els.chatReplayBannerMeta.textContent = `${state.chatReplayRunId} · 数据集 ${ds} · ${replies} · 严格只读隔离`;
    } else {
      els.chatReplayBannerMeta.textContent = "";
    }
  }
  if (els.chatDryRunToggle) {
    els.chatDryRunToggle.classList.toggle("hidden", isReplay);
  }
  if (els.chatGroupDryRunToggle && isReplay) {
    els.chatGroupDryRunToggle.classList.add("hidden");
  }
  const modeCtrl = document.getElementById("chat-session-mode-control");
  if (modeCtrl && isReplay) {
    modeCtrl.classList.add("hidden");
  }
  const policyBtn = document.getElementById("btn-session-policy-modal");
  if (policyBtn) {
    policyBtn.classList.toggle("hidden", isReplay);
  }
  if (els.chatModelPresetSelect && isReplay) {
    els.chatModelPresetSelect.classList.add("hidden");
  }
  if (els.chatPrivateDryRunHint && isReplay) {
    els.chatPrivateDryRunHint.classList.add("hidden");
  }
  if (els.chatAutoRefreshToggle) {
    els.chatAutoRefreshToggle.disabled = isReplay;
    if (isReplay) {
      els.chatAutoRefreshToggle.classList.remove("is-active");
      els.chatAutoRefreshToggle.setAttribute("aria-pressed", "false");
      const lbl = els.chatAutoRefreshToggle.querySelector(".auto-refresh-label");
      if (lbl) {
        lbl.textContent = "自动刷新：回放禁用";
      }
    } else {
      syncChatAutoRefreshButton();
    }
  }
}

function resetChatroomStateForModeSwitch() {
  stopChatPolling();
  if (state.chatMsgSearchTimer) {
    window.clearTimeout(state.chatMsgSearchTimer);
    state.chatMsgSearchTimer = null;
  }
  if (state.chatSessionSearchTimer) {
    window.clearTimeout(state.chatSessionSearchTimer);
    state.chatSessionSearchTimer = null;
  }
  state.chatSessionsReqSeq += 1;
  state.chatMsgsReqSeq += 1;
  state.chatBgReqSeq += 1;
  state.chatProfileReqSeq += 1;
  state.profilePopoverReqSeq += 1;
  state.mcModalReqSeq += 1;
  closeMcModal();
  state.chatSessions = [];
  state.chatSessionsSignature = "";
  state.chatActiveSessionKey = "";
  state.chatActiveSession = null;
  state.chatMessages = [];
  state.chatEpisodes = [];
  state.chatTopicsMap = new Map();
  state.chatTopicFilter = null;
  state.chatTopicsSignature = "";
  state.chatHasMore = false;
  state.chatOldestId = null;
  state.chatLoadingMore = false;
  state.chatMsgsLoading = false;
  state.chatTracesById = new Map();
  state.chatTracesByMsgId = new Map();
  state.chatCallBadgesByTraceId = new Map();
  state.chatTracePayloadCache = new Map();
  state.chatSelectedTraceId = "";
  state.chatBgCalls = [];
  state.chatBgLoading = false;
  state.chatMsgQuery = "";
  state.chatSessionQuery = "";
  state.chatCallFilter = "all";
  state.chatFilterBotOnly = false;
  if (els.chatMsgSearch) {
    els.chatMsgSearch.value = "";
  }
  if (els.chatSessionSearch) {
    els.chatSessionSearch.value = "";
  }
  if (els.chatFilterBotOnly) {
    els.chatFilterBotOnly.checked = false;
  }
  syncChatCallFilterChipsDom();
  switchChatSubview("stream");
  closeChatMemberPopover();
  clearChatUnreadNewPill();
  closeChatTraceDrawer();
  renderChatTopicBar();
  renderChatSessionList();
  renderActiveChatHeader();
  if (els.chatMessagesStream) {
    els.chatMessagesStream.textContent = "";
  }
}

function enterChatReplayMode(runMeta) {
  if (!runMeta || !runMeta.run_id) return;
  stopChatPolling();
  state.chatReplayRunId = String(runMeta.run_id);
  state.chatReplayRunMeta = runMeta;
  resetChatroomStateForModeSwitch();
  syncChatReplayBannerDom();
  if (state.activePage === "chats") {
    reclampChatColumns();
    void loadChatSessions({ keepSelection: false });
  } else {
    switchPage("chats");
  }
}

function exitChatReplayMode({ targetPage = "eval-replay" } = {}) {
  state.chatReplayRunId = null;
  state.chatReplayRunMeta = null;
  resetChatroomStateForModeSwitch();
  syncChatReplayBannerDom();
  if (targetPage === "chats") {
    if (state.activePage !== "chats") {
      switchPage("chats");
    } else {
      reclampChatColumns();
      void loadChatSessions({ keepSelection: false });
      startChatPolling();
    }
  } else {
    switchPage(targetPage);
  }
}

function syncEvalCompareButton() {
  if (!els.btnEvalCompare) return;
  const count = state.evalSelectedRunIds.length;
  els.btnEvalCompare.textContent = `对比所选 (${count})`;
  els.btnEvalCompare.disabled = count !== 2;
}

function renderEvalDatasetsBar() {
  const host = els.evalDatasetsBar;
  if (!host) return;
  host.textContent = "";
  const datasets = Array.isArray(state.evalDatasets) ? state.evalDatasets : [];
  if (datasets.length === 0) {
    const empty = document.createElement("div");
    empty.className = "eval-datasets-empty";
    empty.textContent = "暂未导出离线数据集（可使用 python -m spectra.eval_replay export-dataset 导出）。";
    host.appendChild(empty);
    return;
  }
  const frag = document.createDocumentFragment();
  for (const ds of datasets) {
    const chip = document.createElement("div");
    chip.className = "eval-dataset-chip";

    const nameEl = document.createElement("div");
    nameEl.className = "eval-dataset-name mono";
    nameEl.textContent = String(ds.dataset_id || "--");

    const groupsArr = Array.isArray(ds.groups) ? ds.groups : [];
    const evCount = Number(ds.event_count ?? ds.total_events ?? 0);
    const metaEl = document.createElement("div");
    metaEl.className = "eval-dataset-meta mono";
    metaEl.textContent = `${evCount} 条消息 · ${groupsArr.length} 个群 · ${formatEvalEpochShort(ds.start_ts)} ~ ${formatEvalEpochShort(ds.end_ts)}`;

    chip.append(nameEl, metaEl);
    frag.appendChild(chip);
  }
  host.appendChild(frag);
}

function _mkEvalKpiPill(label, value, extraCls = "") {
  const pill = document.createElement("div");
  pill.className = `eval-kpi-pill ${extraCls}`.trim();
  const l = document.createElement("span");
  l.className = "eval-kpi-label";
  l.textContent = label;
  const v = document.createElement("span");
  v.className = "eval-kpi-value mono";
  v.textContent = value;
  pill.append(l, v);
  return pill;
}

function renderEvalComparePanel() {
  const panel = els.evalComparePanel;
  const host = els.evalCompareTableHost;
  if (!panel || !host) return;
  if (!state.evalCompareOpen || state.evalSelectedRunIds.length !== 2) {
    panel.classList.add("hidden");
    host.textContent = "";
    return;
  }
  const [idA, idB] = state.evalSelectedRunIds;
  const runA = state.evalRuns.find((r) => r.run_id === idA);
  const runB = state.evalRuns.find((r) => r.run_id === idB);
  if (!runA || !runB) {
    panel.classList.add("hidden");
    host.textContent = "";
    return;
  }
  const kA = runA.kpis || {};
  const kB = runB.kpis || {};
  const botsA = Array.isArray(kA.detected_external_bots) ? kA.detected_external_bots.length : 0;
  const botsB = Array.isArray(kB.detected_external_bots) ? kB.detected_external_bots.length : 0;

  const rows = [
    ["回复数", Number(kA.total_replies || 0), Number(kB.total_replies || 0), ""],
    ["回复率 (%)", Number(kA.reply_rate_pct || 0), Number(kB.reply_rate_pct || 0), "%"],
    ["中位字数", Number(kA.reply_len_median || 0), Number(kB.reply_len_median || 0), ""],
    ["≤10字占比 (%)", Number(kA.reply_le_10_pct || 0), Number(kB.reply_le_10_pct || 0), "%"],
    ["表情包轻推", Number(kA.sticker_nudge_count || 0), Number(kB.sticker_nudge_count || 0), ""],
    ["表情包检索 (&&)", Number(kA.sticker_query_count || 0), Number(kB.sticker_query_count || 0), ""],
    ["表情包实发", Number(kA.sticker_sent_count || 0), Number(kB.sticker_sent_count || 0), ""],
    ["表情包率 (%)", Number(kA.sticker_rate_pct || 0), Number(kB.sticker_rate_pct || 0), "%"],
    ["识别外部 Bot 数", botsA, botsB, ""],
    ["对 Bot 互回率 (%)", Number(kA.reply_to_bot_rate_pct || 0), Number(kB.reply_to_bot_rate_pct || 0), "%"],
    ["模型调用数", Number(kA.model_calls_total || 0), Number(kB.model_calls_total || 0), ""],
    ["总输入 Token", Number(kA.total_input_tokens || 0), Number(kB.total_input_tokens || 0), ""],
    ["总输出 Token", Number(kA.total_output_tokens || 0), Number(kB.total_output_tokens || 0), ""],
    ["报错数", Number(kA.error_count || 0), Number(kB.error_count || 0), ""],
  ];

  host.textContent = "";
  const table = document.createElement("table");
  table.className = "eval-compare-table";

  const thead = document.createElement("thead");
  const headTr = document.createElement("tr");
  for (const text of ["指标", `Run A (${idA})`, `Run B (${idB})`, "差值 Δ (B - A)"]) {
    const th = document.createElement("th");
    th.textContent = text;
    headTr.appendChild(th);
  }
  thead.appendChild(headTr);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const [label, a, b, unit] of rows) {
    const tr = document.createElement("tr");
    const tdLabel = document.createElement("td");
    tdLabel.textContent = label;
    const tdA = document.createElement("td");
    tdA.className = "mono";
    tdA.textContent = `${a}${unit}`;
    const tdB = document.createElement("td");
    tdB.className = "mono";
    tdB.textContent = `${b}${unit}`;
    const delta = Math.round((b - a) * 100) / 100;
    const tdDelta = document.createElement("td");
    tdDelta.className = `mono eval-delta ${delta > 0 ? "is-pos" : delta < 0 ? "is-neg" : ""}`;
    tdDelta.textContent = `${delta > 0 ? "+" : ""}${delta}${unit}`;
    tr.append(tdLabel, tdA, tdB, tdDelta);
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  host.appendChild(table);
  panel.classList.remove("hidden");
}

function renderEvalRunsList() {
  const host = els.evalRunsList;
  if (!host) return;
  host.textContent = "";
  const runs = Array.isArray(state.evalRuns) ? state.evalRuns : [];
  if (els.evalRunsCountBadge) {
    els.evalRunsCountBadge.textContent = `${runs.length} 次回放`;
  }
  if (state.evalLoading && runs.length === 0) {
    const ld = document.createElement("div");
    ld.className = "loading-state";
    ld.textContent = "正在加载回放记录...";
    host.appendChild(ld);
    return;
  }
  if (runs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "暂无离线回放记录（可使用 python -m spectra.eval_replay run 执行回放）。";
    host.appendChild(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const run of runs) {
    const runId = String(run.run_id || "");
    const statusInfo = formatEvalStatusLabel(run.status);
    const isRunning = String(run.status || "").toLowerCase() === "running";
    const kpis = run.kpis && typeof run.kpis === "object" ? run.kpis : {};
    const isSelected = state.evalSelectedRunIds.includes(runId);

    const card = document.createElement("article");
    card.className = `eval-run-card ${isSelected ? "is-selected" : ""}`;
    card.dataset.runId = runId;

    const head = document.createElement("div");
    head.className = "eval-run-card-head";

    const left = document.createElement("div");
    left.className = "eval-run-card-title-row";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "eval-run-select-cb";
    cb.checked = isSelected;
    cb.setAttribute("aria-label", `选择回放 ${runId} 进行对比`);
    cb.addEventListener("change", () => {
      if (cb.checked) {
        if (!state.evalSelectedRunIds.includes(runId)) {
          if (state.evalSelectedRunIds.length >= 2) {
            state.evalSelectedRunIds.shift();
          }
          state.evalSelectedRunIds.push(runId);
        }
      } else {
        state.evalSelectedRunIds = state.evalSelectedRunIds.filter((x) => x !== runId);
        if (state.evalSelectedRunIds.length < 2) {
          state.evalCompareOpen = false;
        }
      }
      syncEvalCompareButton();
      renderEvalComparePanel();
      renderEvalRunsList();
    });

    const idEl = document.createElement("span");
    idEl.className = "eval-run-id mono";
    idEl.textContent = runId;

    const statusBadge = document.createElement("span");
    statusBadge.className = `pill eval-status-badge ${statusInfo.cls}`;
    statusBadge.textContent = statusInfo.text;

    const modeBadge = document.createElement("span");
    modeBadge.className = "pill mono";
    modeBadge.textContent = String(run.mode || "cold") === "warm" ? "热启动 (warm)" : "冷启动 (cold)";

    left.append(cb, idEl, statusBadge, modeBadge);
    if (run.git_commit) {
      const commitBadge = document.createElement("span");
      commitBadge.className = "pill mono";
      commitBadge.textContent = `@${String(run.git_commit).slice(0, 7)}`;
      left.appendChild(commitBadge);
    }

    const actions = document.createElement("div");
    actions.className = "eval-run-card-actions";

    const openBtn = document.createElement("button");
    openBtn.type = "button";
    openBtn.className = "btn btn-primary btn-sm";
    openBtn.textContent = "打开聊天室回放";
    openBtn.addEventListener("click", () => enterChatReplayMode(run));

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn btn-danger btn-sm";
    delBtn.textContent = "删除";
    delBtn.disabled = isRunning;
    if (isRunning) {
      delBtn.title = "运行中的回放任务禁止删除";
    }
    delBtn.addEventListener("click", () => {
      void deleteEvalRun(runId);
    });

    actions.append(openBtn, delBtn);
    head.append(left, actions);

    const sub = document.createElement("div");
    sub.className = "eval-run-card-sub mono";
    const groupCount = Array.isArray(run.groups) ? run.groups.length : 0;
    sub.textContent = `数据集：${run.dataset_id || "--"} · 切片：${formatEvalEpochShort(run.slice_start_ts)} ~ ${formatEvalEpochShort(run.slice_end_ts)} · ${groupCount} 个群 · 已处理 ${run.processed_events ?? 0}/${run.total_events ?? 0} 条`;

    const kpiRow = document.createElement("div");
    kpiRow.className = "eval-kpi-row";
    const totalReplies = Number(kpis.total_replies || 0);
    const replyRate = Number(kpis.reply_rate_pct || 0);
    const lenMedian = Number(kpis.reply_len_median || 0);
    const le10Pct = Number(kpis.reply_le_10_pct || 0);
    const sNudge = Number(kpis.sticker_nudge_count || 0);
    const sQuery = Number(kpis.sticker_query_count || 0);
    const sSent = Number(kpis.sticker_sent_count || 0);
    const botsCount = Array.isArray(kpis.detected_external_bots)
      ? kpis.detected_external_bots.length
      : 0;
    const botRate = Number(kpis.reply_to_bot_rate_pct || 0);
    const skipEntries = Object.entries(kpis.skip_reasons || {})
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .slice(0, 3)
      .map(([k, v]) => `${k}:${v}`)
      .join(" / ");
    const totalTokens =
      Number(kpis.total_input_tokens || 0) + Number(kpis.total_output_tokens || 0);
    const errCount = Number(kpis.error_count || 0);

    kpiRow.append(
      _mkEvalKpiPill("回复数 & 回复率", `${totalReplies} (${replyRate}%)`),
      _mkEvalKpiPill("中位字数 & ≤10字", `${lenMedian}字 · ${le10Pct}%`),
      _mkEvalKpiPill("表情包 轻推→&&→实发", `${sNudge} → ${sQuery} → ${sSent}`),
      _mkEvalKpiPill("外部 Bot & 互回率", `${botsCount} 个 · ${botRate}%`),
      _mkEvalKpiPill("主要拦截分布", skipEntries || "无"),
      _mkEvalKpiPill(
        "Token & 报错",
        `${totalTokens.toLocaleString()} tok · ${errCount} err`,
        errCount > 0 ? "is-warn" : ""
      )
    );

    card.append(head, sub, kpiRow);
    frag.appendChild(card);
  }
  host.appendChild(frag);
}

async function deleteEvalRun(runId) {
  if (!runId) return;
  if (!window.confirm(`确认删除离线回放记录「${runId}」及其本地回放数据库吗？此操作不可撤销。`)) {
    return;
  }
  try {
    const res = await apiFetch(`/api/eval/runs/${encodeURIComponent(runId)}`, {
      method: "DELETE",
    });
    if (res.status === 401) {
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok) {
      showToast(res.data?.detail || "删除回放记录失败。", "danger");
      return;
    }
    state.evalSelectedRunIds = state.evalSelectedRunIds.filter((x) => x !== runId);
    if (state.evalSelectedRunIds.length < 2) {
      state.evalCompareOpen = false;
    }
    if (state.chatReplayRunId === runId) {
      exitChatReplayMode({ targetPage: "eval-replay" });
    }
    showToast(`已删除回放记录：${runId}`, "success");
    await loadEvalReplayPage();
  } catch (err) {
    showToast(
      `删除回放记录失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  }
}

async function loadEvalReplayPage() {
  state.evalLoading = true;
  syncEvalCompareButton();
  try {
    const [dsRes, runsRes] = await Promise.all([
      apiFetch("/api/eval/datasets"),
      apiFetch("/api/eval/runs"),
    ]);
    if (dsRes.status === 401 || runsRes.status === 401) {
      stopAllPolling();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (dsRes.ok) {
      state.evalDatasets = Array.isArray(dsRes.data?.datasets) ? dsRes.data.datasets : [];
    }
    if (runsRes.ok) {
      state.evalRuns = Array.isArray(runsRes.data?.runs) ? runsRes.data.runs : [];
      const validIds = new Set(state.evalRuns.map((r) => r.run_id));
      state.evalSelectedRunIds = state.evalSelectedRunIds.filter((id) => validIds.has(id));
      if (state.evalSelectedRunIds.length < 2) {
        state.evalCompareOpen = false;
      }
    } else {
      showToast(runsRes.data?.detail || "加载回放记录失败。", "danger");
    }
  } catch (err) {
    showToast(
      `加载回放评测数据失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    state.evalLoading = false;
    syncEvalCompareButton();
    renderEvalDatasetsBar();
    renderEvalComparePanel();
    renderEvalRunsList();
  }
}

// ---------------------------------------------------------------------------
// PR #113: Unified Background Trace Modal (Diary & Profile Synthesis / Memory)
// ---------------------------------------------------------------------------

const BG_TRACE_PREFIXES = [
  "diary:",
  "profile:",
  "memory:",
  "kb:",
  "detective:",
  "reembed:",
  "sticker:",
  "sticker_collect:",
  "sticker_agent:",
  "sticker_ai:",
  "preset_test:",
];

const BG_TRACE_STAGE_META = {
  jev_diary: { icon: "①", label: "Jev 价值评分", cls: "is-jev" },
  diary_session: { icon: "②", label: "分身笔记", cls: "is-llm" },
  diary_summary: { icon: "③", label: "主笔汇总日记", cls: "is-llm" },
  signature: { icon: "④", label: "自动个性签名", cls: "is-tool" },
  profile_synthesis: { icon: "🧩", label: "画像合成", cls: "is-llm" },
  profile_compress: { icon: "✂️", label: "长度压缩", cls: "is-tool" },
  profile_observe: { icon: "👁️", label: "话题观察", cls: "is-jev" },
  memory_extract: { icon: "🧠", label: "记忆提取", cls: "is-llm" },
};

const bgTraceState = {
  open: false,
  loading: false,
  reqSeq: 0,
  mode: "",
  title: "",
  subtitle: "",
  runs: [],
  expandedTraceIds: new Set(),
  highlightSessionKey: "",
  runId: "",
  error: "",
  bound: false,
};

export function isBackgroundTraceId(traceId) {
  const tid = String(traceId || "").trim();
  if (!tid) return true;
  return BG_TRACE_PREFIXES.some((prefix) => tid.startsWith(prefix));
}

export function isBackgroundCall(call) {
  if (!call || typeof call !== "object") return false;
  return isBackgroundTraceId(call.trace_id);
}

export function getBgTraceStageMeta(scene, roleLabel = "") {
  const key = String(scene || "").trim();
  if (BG_TRACE_STAGE_META[key]) {
    return BG_TRACE_STAGE_META[key];
  }
  return getModelCallSceneMeta(key, roleLabel);
}

function _getBgTraceEls() {
  if (typeof document === "undefined") return {};
  return {
    modal: document.getElementById("bg-trace-modal"),
    title: document.getElementById("bg-trace-modal-title"),
    subtitle: document.getElementById("bg-trace-modal-subtitle"),
    close: document.getElementById("bg-trace-modal-close"),
    body: document.getElementById("bg-trace-modal-body"),
  };
}

function _ensureBgTraceModalBound() {
  if (bgTraceState.bound || typeof document === "undefined") return;
  const dom = _getBgTraceEls();
  if (!dom.modal) return;
  bgTraceState.bound = true;
  if (dom.close) {
    dom.close.addEventListener("click", () => closeBgTraceModal());
  }
  dom.modal.addEventListener("click", (ev) => {
    if (ev.target === dom.modal) closeBgTraceModal();
  });
}

function _formatBgTraceTokens(run) {
  const inp = Number(run?.total_input_tokens ?? run?.input_tokens ?? 0);
  const cached = Number(run?.total_cached_tokens ?? run?.cached_tokens ?? 0);
  const out = Number(run?.total_output_tokens ?? run?.output_tokens ?? 0);
  const cachePct = inp > 0 ? Math.round((cached / inp) * 100) : 0;
  return `入 ${inp.toLocaleString()} (缓 ${cachePct}%) · 出 ${out.toLocaleString()}`;
}

export function closeBgTraceModal() {
  bgTraceState.open = false;
  bgTraceState.loading = false;
  bgTraceState.reqSeq += 1;
  const dom = _getBgTraceEls();
  if (dom.modal) dom.modal.classList.add("hidden");
}

export function renderBgTraceModal() {
  _ensureBgTraceModalBound();
  const dom = _getBgTraceEls();
  if (!dom.modal || !dom.body) return;
  dom.modal.classList.toggle("hidden", !bgTraceState.open);
  if (!bgTraceState.open) return;

  if (dom.title) dom.title.textContent = bgTraceState.title || "后台任务 Trace 透视";
  if (dom.subtitle) dom.subtitle.textContent = bgTraceState.subtitle || "";
  dom.body.textContent = "";

  if (bgTraceState.loading) {
    const ld = document.createElement("div");
    ld.className = "loading-state";
    ld.textContent = "正在加载后台模型调用 Trace...";
    dom.body.appendChild(ld);
    return;
  }

  if (bgTraceState.error) {
    const errBox = document.createElement("div");
    errBox.className = "bg-trace-empty";
    errBox.textContent = bgTraceState.error;
    dom.body.appendChild(errBox);
    return;
  }

  const runs = Array.isArray(bgTraceState.runs) ? bgTraceState.runs : [];
  if (runs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "bg-trace-empty";
    empty.textContent = "暂无对应的后台模型调用记录（可能尚未执行或早于流水采集启用）。";
    dom.body.appendChild(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  runs.forEach((run, idx) => {
    const traceId = String(run.trace_id || `run-${idx}`);
    const expanded = bgTraceState.expandedTraceIds.has(traceId);
    const card = document.createElement("section");
    card.className = "bg-trace-run-card";
    card.dataset.traceId = traceId;

    const headBtn = document.createElement("button");
    headBtn.type = "button";
    headBtn.className = "bg-trace-run-head";
    headBtn.setAttribute("aria-expanded", String(expanded));

    const left = document.createElement("div");
    left.className = "bg-trace-run-head-left";
    const chev = document.createElement("span");
    chev.className = "bg-trace-run-chevron";
    chev.textContent = expanded ? "▾" : "▸";
    const timeEl = document.createElement("span");
    timeEl.className = "bg-trace-run-time mono";
    timeEl.textContent = formatChatTime(run.started_at, false);
    left.append(chev, timeEl);
    if (idx === 0 && runs.length > 1) {
      left.appendChild(makeDiaryBadge("最新", "persona-badge persona-badge-accent"));
    }
    if (run.legacy) {
      left.appendChild(makeDiaryBadge("历史归并", "pill"));
    }

    const right = document.createElement("div");
    right.className = "bg-trace-run-head-right";
    right.append(
      makeDiaryBadge(`${Number(run.call_count || 0)} 步`, "pill mono"),
      makeDiaryBadge(formatLatencyShort(run.total_latency_ms) || "0ms", "pill mono"),
      makeDiaryBadge(_formatBgTraceTokens(run), "pill mono")
    );
    const errCnt = Number(run.error_count || 0);
    right.appendChild(
      makeDiaryBadge(
        errCnt > 0 ? `${errCnt} 失败` : "全部成功",
        errCnt > 0 ? "mc-status-badge is-err" : "mc-status-badge is-ok"
      )
    );

    headBtn.append(left, right);
    headBtn.addEventListener("click", () => {
      if (bgTraceState.expandedTraceIds.has(traceId)) {
        bgTraceState.expandedTraceIds.delete(traceId);
      } else {
        bgTraceState.expandedTraceIds.add(traceId);
      }
      renderBgTraceModal();
    });
    card.appendChild(headBtn);

    const stepsWrap = document.createElement("div");
    stepsWrap.className = expanded ? "bg-trace-run-steps" : "bg-trace-run-steps hidden";
    const calls = Array.isArray(run.calls) ? run.calls : [];
    for (const c of calls) {
      const stage = getBgTraceStageMeta(c.scene, c.role_label);
      const stMeta = formatModelCallStatus(c);
      const isHighlighted =
        Boolean(bgTraceState.highlightSessionKey) &&
        String(c.session_key || "") === bgTraceState.highlightSessionKey;
      const rowBtn = document.createElement("button");
      rowBtn.type = "button";
      rowBtn.className = [
        "bg-trace-step-row",
        isHighlighted ? "is-highlighted" : "",
        stMeta.isError ? "is-error" : "",
      ]
        .filter(Boolean)
        .join(" ");
      rowBtn.dataset.callId = String(c.id || "");
      rowBtn.dataset.sessionKey = String(c.session_key || "");

      const stepLeft = document.createElement("div");
      stepLeft.className = "bg-trace-step-left";
      const badge = document.createElement("span");
      badge.className = `chat-call-badge ${stage.cls || "is-llm"} bg-trace-step-stage`;
      badge.textContent = `${stage.icon} ${stage.label}`;
      stepLeft.appendChild(badge);
      if (c.session_key) {
        const skSpan = document.createElement("span");
        skSpan.className = "bg-trace-step-session mono";
        skSpan.textContent = c.session_key;
        stepLeft.appendChild(skSpan);
      }

      const stepRight = document.createElement("div");
      stepRight.className = "bg-trace-step-right";
      const modelSpan = document.createElement("span");
      modelSpan.className = "bg-trace-step-meta mono";
      modelSpan.textContent = c.model || "—";
      const latSpan = document.createElement("span");
      latSpan.className = "bg-trace-step-meta mono";
      latSpan.textContent = formatLatencyShort(c.latency_ms) || "0ms";
      const tokSpan = document.createElement("span");
      tokSpan.className = "bg-trace-step-meta mono";
      tokSpan.textContent = formatModelCallTokensSummary(c);
      const stBadge = document.createElement("span");
      stBadge.className = `mc-status-badge ${stMeta.cls}`;
      stBadge.textContent = stMeta.label;
      stepRight.append(modelSpan, latSpan, tokSpan, stBadge);

      rowBtn.append(stepLeft, stepRight);
      rowBtn.addEventListener("click", () => {
        void openModelCallDetailModal(c.id, {
          title: `${stage.icon} ${stage.label} · #${c.id}`,
          runId: bgTraceState.runId,
        });
      });
      stepsWrap.appendChild(rowBtn);
    }
    card.appendChild(stepsWrap);
    frag.appendChild(card);
  });

  dom.body.appendChild(frag);
}

async function _loadBgTraceModal({ url, title, subtitle, mode, highlightSessionKey = "", runId = "" }) {
  _ensureBgTraceModalBound();
  const reqSeq = ++bgTraceState.reqSeq;
  bgTraceState.open = true;
  bgTraceState.loading = true;
  bgTraceState.mode = mode;
  bgTraceState.title = title;
  bgTraceState.subtitle = subtitle;
  bgTraceState.runs = [];
  bgTraceState.expandedTraceIds = new Set();
  bgTraceState.highlightSessionKey = String(highlightSessionKey || "").trim();
  bgTraceState.runId = String(runId || "").trim();
  bgTraceState.error = "";
  renderBgTraceModal();

  try {
    const finalUrl = bgTraceState.runId
      ? `${url}${url.includes("?") ? "&" : "?"}run_id=${encodeURIComponent(bgTraceState.runId)}`
      : url;
    const res = await apiFetch(finalUrl);
    if (reqSeq !== bgTraceState.reqSeq || !bgTraceState.open) return;
    if (res.status === 401) {
      closeBgTraceModal();
      openAuthModal("访问令牌无效或已过期，请重新验证。");
      return;
    }
    if (!res.ok) {
      bgTraceState.error = res.data?.detail || "加载后台 Trace 失败。";
      bgTraceState.loading = false;
      renderBgTraceModal();
      return;
    }
    const runs = Array.isArray(res.data?.runs) ? res.data.runs : [];
    bgTraceState.runs = runs;
    if (runs.length > 0) {
      bgTraceState.expandedTraceIds.add(String(runs[0].trace_id || "run-0"));
    }
    bgTraceState.loading = false;
    renderBgTraceModal();
  } catch (err) {
    if (reqSeq !== bgTraceState.reqSeq || !bgTraceState.open) return;
    bgTraceState.error = `加载后台 Trace 失败：${err instanceof Error ? err.message : String(err)}`;
    bgTraceState.loading = false;
    renderBgTraceModal();
  }
}

export async function openDiaryTraceModal(
  diaryDate,
  { highlightSessionKey = "", runId = "" } = {}
) {
  const target = String(diaryDate || "").trim();
  if (!target) return;
  const sub = highlightSessionKey
    ? `日期 ${target} · 高亮会话 ${highlightSessionKey}`
    : `日期 ${target} · 点击任意步骤查看完整 Prompt 与原始输出`;
  await _loadBgTraceModal({
    url: `/api/diaries/${encodeURIComponent(target)}/traces`,
    title: `${target} 日记生成 Trace`,
    subtitle: sub,
    mode: "diary",
    highlightSessionKey,
    runId,
  });
}

export async function openProfileTraceModal(
  sessionKey,
  { label = "", limit = 40, runId = "" } = {}
) {
  const sk = String(sessionKey || "").trim();
  if (!sk) return;
  const params = new URLSearchParams({
    session_key: sk,
    limit: String(limit),
  });
  await _loadBgTraceModal({
    url: `/api/profiles/traces?${params.toString()}`,
    title: "群画像与记忆巩固 Trace",
    subtitle: `${label ? `${label} · ` : ""}${sk} · 点击任意步骤查看完整 Prompt 与原始输出`,
    mode: "profile",
    highlightSessionKey: "",
    runId,
  });
}

/* === PR #115: Session Silence Policy & Modal === */

const sessionPolicyState = {
  open: false,
  loading: false,
  error: "",
  filter: "all",
  query: "",
  globalMeta: { dry_run: false, group_mode: "blacklist", private_mode: "blacklist" },
  sessions: [],
  personas: [],
  defaultPersonaId: "",
  pendingKeys: new Set(),
  reqSeq: 0,
  wired: false,
};

export function normalizeSessionPolicyMode(raw) {
  const s = String(raw || "").trim().toLowerCase();
  if (s === "live" || s === "dry_run" || s === "disabled") return s;
  return "live";
}

export function applyGlobalDryRunToSessionItem(
  sess,
  {
    dryRun = Boolean(state.dryRun),
    dryRunGroups = state.dryRunGroups,
    dryRunOverrides = state.dryRunOverrides,
  } = {}
) {
  if (!sess || typeof sess !== "object") return sess;
  const sk = getSessionKeyForChat(sess);
  const isGroup = Boolean(
    sess.chat_type === "group" || sess.kind === "group" || sk.startsWith("group:")
  );
  const gid = isGroup
    ? String(
        sess.group_id || sess.target_id || (sk.startsWith("group:") ? sk.slice(6) : "")
      ).trim()
    : "";
  const overrides = dryRunOverrides || {};
  const hasOverride =
    Boolean(sk) &&
    Object.prototype.hasOwnProperty.call(overrides, sk) &&
    typeof overrides[sk] === "boolean";
  const overrideVal = hasOverride ? overrides[sk] : null;
  const groupSet = new Set(Array.isArray(dryRunGroups) ? dryRunGroups : []);
  const legacyGroupDry = Boolean(isGroup && gid && groupSet.has(gid));

  let isDryRun = false;
  if (overrideVal !== null) {
    isDryRun = overrideVal;
  } else if (dryRun) {
    isDryRun = true;
  } else if (legacyGroupDry) {
    isDryRun = true;
  }

  sess.is_dry_run = isDryRun;
  sess.dry_run_override = overrideVal;
  if (sess.disabled || sess.mode === "disabled") {
    sess.mode = "disabled";
    sess.disabled = true;
  } else {
    sess.mode = isDryRun ? "dry_run" : "live";
    sess.disabled = false;
  }
  return sess;
}

export function resolveChatSessionMode(sess) {
  if (!sess) return "live";
  if (sess.disabled || sess.mode === "disabled") return "disabled";
  if (state.dryRunLoaded) {
    return getSessionDryRunInfo(sess).isDryRun ? "dry_run" : "live";
  }
  if (sess.mode === "dry_run" || sess.mode === "live") return sess.mode;
  const info = getSessionDryRunInfo(sess);
  return info.isDryRun ? "dry_run" : "live";
}

export function filterSessionPolicyItems(
  items,
  { filter = "all", query = "" } = {}
) {
  const list = Array.isArray(items) ? items : [];
  const normFilter = String(filter || "all").trim().toLowerCase();
  const needle = String(query || "").trim().toLowerCase();
  return list.filter((item) => {
    if (!item || typeof item !== "object") return false;
    if (normFilter === "group" && item.kind !== "group") return false;
    if (normFilter === "private" && item.kind !== "private") return false;
    if (normFilter === "disabled" && item.mode !== "disabled") return false;
    if (needle) {
      const hay = [
        item.display_name || "",
        item.target_id || "",
        item.session_key || "",
        item.persona_id || "",
      ]
        .join(" ")
        .toLowerCase();
      if (!hay.includes(needle)) return false;
    }
    return true;
  });
}

function _sessionPolicyEls() {
  return {
    modal: document.getElementById("session-policy-modal"),
    subtitle: document.getElementById("session-policy-modal-subtitle"),
    refresh: document.getElementById("session-policy-refresh"),
    close: document.getElementById("session-policy-close"),
    search: document.getElementById("session-policy-search"),
    filterTabs: document.getElementById("session-policy-filter-tabs"),
    list: document.getElementById("session-policy-list"),
    topbarCtrl: document.getElementById("chat-session-mode-control"),
    openBtn: document.getElementById("btn-session-policy-modal"),
  };
}

function renderChatSessionModeControl() {
  if (typeof document === "undefined") return;
  const ctrl = document.getElementById("chat-session-mode-control");
  if (!ctrl) return;
  const sess = state.chatActiveSession;
  if (state.chatReplayRunId || !sess) {
    ctrl.classList.add("hidden");
    return;
  }
  const sk = getSessionKeyForChat(sess);
  if (!sk) {
    ctrl.classList.add("hidden");
    return;
  }
  ctrl.classList.remove("hidden");
  const curMode = resolveChatSessionMode(sess);
  const canDisable = sess.can_disable !== false && !sess.is_owner;
  const busy = Boolean(state.dryRunPending || sessionPolicyState.pendingKeys.has(sk));
  const buttons = ctrl.querySelectorAll("[data-session-mode]");
  for (const btn of buttons) {
    const mode = btn.getAttribute("data-session-mode");
    const active = mode === curMode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
    if (mode === "disabled" && !canDisable) {
      btn.disabled = true;
      btn.title = "主人或管理员账号不可彻底停用";
    } else {
      btn.disabled = busy;
      if (mode === "disabled") {
        btn.title = "彻底停用 = 不读不存不处理 0 Token";
      } else if (mode === "dry_run") {
        btn.title = "仅观测（Dry-Run：记录落库与推理但不发往 QQ）";
      } else {
        btn.title = "实盘发言（正常接收并按策略回复）";
      }
    }
  }
}

async function applySessionPolicyMode(sessionKey, nextMode) {
  const sk = String(sessionKey || "").trim();
  const mode = normalizeSessionPolicyMode(nextMode);
  if (!sk || sessionPolicyState.pendingKeys.has(sk)) return false;

  sessionPolicyState.pendingKeys.add(sk);
  renderChatSessionModeControl();
  if (sessionPolicyState.open) renderSessionPolicyModal();

  try {
    const res = await apiFetch("/api/sessions/policy", {
      method: "POST",
      body: JSON.stringify({ session_key: sk, mode }),
    });
    if (res.status === 401) {
      openAuthModal("访问令牌无效，请重新输入。");
      return false;
    }
    if (!res.ok) {
      const detail = res.data?.detail || `更新会话策略失败 (${res.status})`;
      showToast(detail, "danger");
      return false;
    }
    const data = res.data || {};
    const finalMode = normalizeSessionPolicyMode(data.mode || mode);
    const isDisabled = finalMode === "disabled";
    const isDryRun = Boolean(data.is_dry_run);

    if (typeof data.dry_run === "boolean") {
      syncDryRunState(
        data.dry_run,
        Array.isArray(data.dry_run_groups) ? data.dry_run_groups : state.dryRunGroups,
        data.dry_run_overrides !== undefined
          ? data.dry_run_overrides
          : state.dryRunOverrides
      );
    }

    if (Array.isArray(state.chatSessions)) {
      for (const s of state.chatSessions) {
        if (getSessionKeyForChat(s) === sk) {
          s.mode = finalMode;
          s.disabled = isDisabled;
          s.is_dry_run = isDryRun;
          s.dry_run_override = data.dry_run_override ?? null;
        }
      }
      state.chatSessionsSignature = buildChatSessionsSignature(state.chatSessions);
    }
    if (state.chatActiveSession && getSessionKeyForChat(state.chatActiveSession) === sk) {
      state.chatActiveSession.mode = finalMode;
      state.chatActiveSession.disabled = isDisabled;
      state.chatActiveSession.is_dry_run = isDryRun;
      state.chatActiveSession.dry_run_override = data.dry_run_override ?? null;
    }
    for (const item of sessionPolicyState.sessions) {
      if (item.session_key === sk) {
        item.mode = finalMode;
        item.disabled = isDisabled;
        item.dry_run_override = data.dry_run_override ?? null;
      }
    }

    renderChatSessionList();
    renderActiveChatHeader();
    const labelMap = {
      live: "实盘",
      dry_run: "仅观测（Dry-Run）",
      disabled: "彻底停用（0 读取 / 0 Token）",
    };
    showToast(
      `已将 ${sk} 切换为「${labelMap[finalMode]}」${data.hot_reloaded ? "并热生效" : ""}`,
      finalMode === "disabled" ? "warning" : "success"
    );
    return true;
  } catch (err) {
    showToast(
      `切换会话策略失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
    return false;
  } finally {
    sessionPolicyState.pendingKeys.delete(sk);
    renderChatSessionModeControl();
    if (sessionPolicyState.open) renderSessionPolicyModal();
  }
}

async function handleSessionPolicyPersonaChange(item, nextPersonaId, selectEl) {
  if (!item) return;
  const scope = item.kind === "group" ? "group" : "private";
  const targetId = String(item.target_id || "").trim();
  if (!targetId) return;
  const prevPersonaId = item.persona_id || "";
  if (selectEl) selectEl.disabled = true;
  try {
    let res;
    if (!nextPersonaId) {
      res = await apiFetch(
        `/api/persona-bindings/${encodeURIComponent(scope)}/${encodeURIComponent(targetId)}`,
        { method: "DELETE" }
      );
      if (res.status === 404) {
        item.persona_id = null;
        return;
      }
    } else {
      res = await apiFetch("/api/persona-bindings", {
        method: "PUT",
        body: JSON.stringify({
          scope,
          target_id: targetId,
          persona_id: nextPersonaId,
        }),
      });
    }
    if (res.status === 401) {
      openAuthModal("访问令牌无效，请重新输入。");
      if (selectEl) selectEl.value = prevPersonaId;
      return;
    }
    if (!res.ok) {
      showToast(res.data?.detail || `切换人格绑定失败 (${res.status})`, "danger");
      if (selectEl) selectEl.value = prevPersonaId;
      return;
    }
    item.persona_id = nextPersonaId || null;
    showToast(
      nextPersonaId
        ? `已将 ${item.display_name || item.session_key} 绑定人格「${nextPersonaId}」`
        : `已将 ${item.display_name || item.session_key} 恢复为默认人格`,
      "success"
    );
  } catch (err) {
    showToast(
      `更新人格绑定失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
    if (selectEl) selectEl.value = prevPersonaId;
  } finally {
    if (selectEl) selectEl.disabled = false;
  }
}

function renderSessionPolicyModal() {
  const { modal, subtitle, filterTabs, list } = _sessionPolicyEls();
  if (!modal || !list) return;
  modal.classList.toggle("hidden", !sessionPolicyState.open);
  if (!sessionPolicyState.open) return;

  if (subtitle) {
    const g = sessionPolicyState.globalMeta || {};
    const dryText = g.dry_run ? "全局静默（Dry-Run）" : "全局实盘";
    const grpMode = g.group_mode === "whitelist" ? "群白名单" : "群黑名单";
    const prvMode = g.private_mode === "whitelist" ? "私聊白名单" : "私聊黑名单";
    const total = sessionPolicyState.sessions.length;
    const disabledCnt = sessionPolicyState.sessions.filter(
      (s) => s.mode === "disabled"
    ).length;
    subtitle.textContent = `${dryText} · ${grpMode} / ${prvMode} · 共 ${total} 个会话（已停用 ${disabledCnt}）`;
  }

  if (filterTabs) {
    for (const btn of filterTabs.querySelectorAll("[data-policy-filter]")) {
      const f = btn.getAttribute("data-policy-filter");
      const active = f === sessionPolicyState.filter;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
  }

  list.textContent = "";
  if (sessionPolicyState.loading) {
    const el = document.createElement("div");
    el.className = "session-policy-empty";
    el.textContent = "正在加载群聊与私聊策略...";
    list.appendChild(el);
    return;
  }
  if (sessionPolicyState.error) {
    const el = document.createElement("div");
    el.className = "session-policy-empty";
    el.textContent = sessionPolicyState.error;
    list.appendChild(el);
    return;
  }

  const filtered = filterSessionPolicyItems(sessionPolicyState.sessions, {
    filter: sessionPolicyState.filter,
    query: sessionPolicyState.query,
  });
  if (!filtered.length) {
    const el = document.createElement("div");
    el.className = "session-policy-empty";
    el.textContent = "没有匹配的群聊或私聊会话。";
    list.appendChild(el);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const item of filtered) {
    const row = document.createElement("div");
    row.className = "session-policy-row";
    if (item.mode === "disabled") {
      row.classList.add("is-disabled-row");
    }

    const info = document.createElement("div");
    info.className = "session-policy-info";

    const img = document.createElement("img");
    img.className = "chat-avatar";
    img.alt = item.display_name || item.session_key;
    bindAvatarImgSrc(
      img,
      item.kind === "group" ? "group" : "user",
      item.target_id
    );

    const meta = document.createElement("div");
    meta.className = "session-policy-meta";

    const nameRow = document.createElement("div");
    nameRow.className = "session-policy-name-row";

    const nameEl = document.createElement("span");
    nameEl.className = "session-policy-name";
    nameEl.textContent = item.display_name || item.session_key;
    nameRow.appendChild(nameEl);

    nameRow.appendChild(
      makeChatBadge(
        item.kind === "group" ? "群聊" : "私聊",
        item.kind === "group" ? "is-group" : "is-private"
      )
    );
    if (item.joined_live) {
      nameRow.appendChild(makeChatBadge("已加群", "is-live"));
    }
    if (item.kind === "group" && (item.mute || item.is_muted)) {
      const muteBadge = makeChatBadge(
        item.mute?.kind === "whole" ? "全员禁言" : "已禁言",
        "is-muted"
      );
      if (item.mute) {
        muteBadge.title = `${
          item.mute.kind === "whole" ? "全员禁言" : "单人禁言"
        } · ${formatMuteRemainingText(item.mute)} · ${formatMuteSourceLabel(
          item.mute.source
        )}`;
      }
      nameRow.appendChild(muteBadge);
    }
    if (item.is_owner) {
      nameRow.appendChild(makeChatBadge("主人", "is-dryrun"));
    }
    if (item.mode === "disabled") {
      nameRow.appendChild(makeChatBadge("已停用", "is-disabled"));
    }

    const idEl = document.createElement("div");
    idEl.className = "session-policy-id mono";
    idEl.textContent = item.session_key;

    meta.append(nameRow, idEl);
    info.append(img, meta);

    const controls = document.createElement("div");
    controls.className = "session-policy-controls";

    const seg = document.createElement("div");
    seg.className = "session-mode-segmented";
    seg.setAttribute("role", "group");
    seg.setAttribute("aria-label", `${item.display_name || item.session_key} 运行模式`);

    const isPending = sessionPolicyState.pendingKeys.has(item.session_key);
    const modes = [
      { key: "live", label: "实盘", title: "实盘发言（正常收发）" },
      { key: "dry_run", label: "仅观测", title: "Dry-Run：落库推理不发 QQ" },
      {
        key: "disabled",
        label: "彻底停用",
        title: item.can_disable
          ? "彻底停用 = 不读不存不处理 0 Token"
          : "主人或管理员账号不可彻底停用",
      },
    ];
    for (const m of modes) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "session-mode-btn";
      if (m.key === "disabled") btn.classList.add("is-danger");
      btn.setAttribute("data-session-mode", m.key);
      btn.textContent = m.label;
      btn.title = m.title;
      const isActive = item.mode === m.key;
      btn.classList.toggle("is-active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
      btn.disabled = isPending || (m.key === "disabled" && !item.can_disable);
      btn.addEventListener("click", () => {
        if (item.mode === m.key) return;
        void applySessionPolicyMode(item.session_key, m.key);
      });
      seg.appendChild(btn);
    }

    const personaSel = document.createElement("select");
    personaSel.className = "select-input session-policy-persona-select";
    personaSel.setAttribute("aria-label", `${item.display_name || item.session_key} 人格预设`);

    const defOpt = document.createElement("option");
    defOpt.value = "";
    defOpt.textContent = sessionPolicyState.defaultPersonaId
      ? `默认人格 (${sessionPolicyState.defaultPersonaId})`
      : "默认人格";
    personaSel.appendChild(defOpt);

    const knownIds = new Set();
    for (const p of sessionPolicyState.personas) {
      const pid = String(p.id || "").trim();
      if (!pid || knownIds.has(pid)) continue;
      knownIds.add(pid);
      const opt = document.createElement("option");
      opt.value = pid;
      opt.textContent = p.name && p.name !== pid ? `${p.name} (${pid})` : pid;
      personaSel.appendChild(opt);
    }
    if (item.persona_id && !knownIds.has(item.persona_id)) {
      const opt = document.createElement("option");
      opt.value = item.persona_id;
      opt.textContent = item.persona_id;
      personaSel.appendChild(opt);
    }
    personaSel.value = item.persona_id || "";
    personaSel.addEventListener("change", () => {
      void handleSessionPolicyPersonaChange(item, personaSel.value, personaSel);
    });

    const modelSlot = document.createElement("div");
    modelSlot.className = "policy-model-slot";
    modelSlot.setAttribute("data-session-key", item.session_key);

    controls.append(seg, personaSel, modelSlot);
    row.append(info, controls);
    frag.appendChild(row);
  }
  list.appendChild(frag);
}

async function loadSessionPolicies() {
  const reqSeq = ++sessionPolicyState.reqSeq;
  sessionPolicyState.loading = true;
  sessionPolicyState.error = "";
  renderSessionPolicyModal();

  try {
    const [polRes, perRes] = await Promise.all([
      apiFetch("/api/sessions/policies"),
      apiFetch("/api/personas"),
    ]);
    if (reqSeq !== sessionPolicyState.reqSeq || !sessionPolicyState.open) return;
    if (polRes.status === 401 || perRes.status === 401) {
      closeSessionPolicyModal();
      openAuthModal("访问令牌无效，请重新输入。");
      return;
    }
    if (!polRes.ok) {
      sessionPolicyState.error =
        polRes.data?.detail || `加载会话策略失败 (${polRes.status})`;
      sessionPolicyState.loading = false;
      renderSessionPolicyModal();
      return;
    }
    sessionPolicyState.globalMeta = polRes.data?.global || {
      dry_run: Boolean(state.dryRun),
      group_mode: "blacklist",
      private_mode: "blacklist",
    };
    sessionPolicyState.sessions = Array.isArray(polRes.data?.sessions)
      ? polRes.data.sessions
      : [];
    if (perRes.ok && perRes.data) {
      sessionPolicyState.personas = Array.isArray(perRes.data.personas)
        ? perRes.data.personas
        : [];
      sessionPolicyState.defaultPersonaId = String(
        perRes.data.default_persona_id || ""
      ).trim();
    }
    sessionPolicyState.loading = false;
    renderSessionPolicyModal();
  } catch (err) {
    if (reqSeq !== sessionPolicyState.reqSeq || !sessionPolicyState.open) return;
    sessionPolicyState.error = `加载会话策略失败：${err instanceof Error ? err.message : String(err)}`;
    sessionPolicyState.loading = false;
    renderSessionPolicyModal();
  }
}

export function openSessionPolicyModal() {
  if (state.chatReplayRunId) {
    showToast("回放只读模式不支持编辑群聊策略。", "warning");
    return;
  }
  bindSessionPolicyEvents();
  sessionPolicyState.open = true;
  renderSessionPolicyModal();
  void loadSessionPolicies();
}

export function closeSessionPolicyModal() {
  sessionPolicyState.open = false;
  const { modal } = _sessionPolicyEls();
  if (modal) modal.classList.add("hidden");
}

function bindSessionPolicyEvents() {
  if (typeof document === "undefined" || sessionPolicyState.wired) return;
  sessionPolicyState.wired = true;
  const { modal, refresh, close, search, filterTabs, topbarCtrl, openBtn } =
    _sessionPolicyEls();
  if (openBtn) {
    openBtn.addEventListener("click", () => {
      openSessionPolicyModal();
    });
  }
  if (topbarCtrl) {
    topbarCtrl.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-session-mode]") : null;
      if (!btn || btn.disabled) return;
      const nextMode = btn.getAttribute("data-session-mode");
      const sess = state.chatActiveSession;
      if (!nextMode || !sess) return;
      const sk = getSessionKeyForChat(sess);
      if (!sk || resolveChatSessionMode(sess) === nextMode) return;
      void applySessionPolicyMode(sk, nextMode);
    });
  }
  if (close) {
    close.addEventListener("click", () => closeSessionPolicyModal());
  }
  if (refresh) {
    refresh.addEventListener("click", () => void loadSessionPolicies());
  }
  if (modal) {
    modal.addEventListener("click", (ev) => {
      if (ev.target === modal) closeSessionPolicyModal();
    });
  }
  if (search) {
    search.addEventListener("input", () => {
      sessionPolicyState.query = search.value || "";
      renderSessionPolicyModal();
    });
  }
  if (filterTabs) {
    filterTabs.addEventListener("click", (ev) => {
      const target = ev.target instanceof Element ? ev.target : null;
      const btn = target ? target.closest("[data-policy-filter]") : null;
      if (!btn) return;
      const f = btn.getAttribute("data-policy-filter");
      if (!f || f === sessionPolicyState.filter) return;
      sessionPolicyState.filter = f;
      renderSessionPolicyModal();
    });
  }
}

// === PR #116: Model Presets Management & Chatroom Switcher ===
const modelPresetsState = {
  loaded: false,
  loading: false,
  builtinDefault: null,
  presets: [],
  defaultPresetId: "",
  sessionPresetOverrides: {},
  availableSessions: [],
  testResults: new Map(),
  testingIds: new Set(),
  modalOpen: false,
  editingId: "",
  eventsBound: false,
};

function _getMpEls() {
  if (typeof document === "undefined") return {};
  return {
    grid: document.getElementById("model-presets-grid"),
    btnNew: document.getElementById("btn-model-preset-new"),
    btnRefresh: document.getElementById("btn-model-presets-refresh"),
    bindingForm: document.getElementById("mp-binding-form"),
    bindingScope: document.getElementById("mp-binding-scope"),
    bindingTargetId: document.getElementById("mp-binding-target-id"),
    bindingPresetSelect: document.getElementById("mp-binding-preset-select"),
    sessionsList: document.getElementById("mp-sessions-list"),
    modal: document.getElementById("model-preset-modal"),
    modalTitle: document.getElementById("model-preset-modal-title"),
    form: document.getElementById("model-preset-form"),
    fieldId: document.getElementById("mp-field-id"),
    fieldName: document.getElementById("mp-field-name"),
    fieldModel: document.getElementById("mp-field-model"),
    fieldFallback: document.getElementById("mp-field-fallback-model"),
    fieldBaseUrl: document.getElementById("mp-field-base-url"),
    fieldApiFormat: document.getElementById("mp-field-api-format"),
    fieldPromptCacheTtl: document.getElementById("mp-field-prompt-cache-ttl"),
    fieldApiKey: document.getElementById("mp-field-api-key"),
    fieldDefaultEffort: document.getElementById("mp-field-default-effort"),
    fieldHighEffort: document.getElementById("mp-field-high-effort"),
    fieldTemperature: document.getElementById("mp-field-temperature"),
    fieldMaxTokens: document.getElementById("mp-field-max-tokens"),
    fieldTimeoutSec: document.getElementById("mp-field-timeout-sec"),
    modalError: document.getElementById("model-preset-modal-error"),
    modalCancel: document.getElementById("model-preset-modal-cancel"),
    modalSave: document.getElementById("model-preset-modal-save"),
  };
}

export function buildModelPresetSelectOptions(
  presets,
  defaultPresetId = "",
  { includeFollowDefault = true, followPrefix = "跟随主 Agent 默认" } = {}
) {
  const list = Array.isArray(presets) ? presets : [];
  const defId = String(defaultPresetId || "").trim();
  const defPreset = defId ? list.find((p) => p && p.id === defId) : null;
  const defLabel = defPreset
    ? `${defPreset.name || defPreset.id} (${defPreset.effective_model || defPreset.model || ""})`
    : "全局默认";
  const opts = [];
  if (includeFollowDefault) {
    opts.push({ value: "", label: `${followPrefix}（${defLabel}）` });
  }
  for (const p of list) {
    if (!p || !p.id) continue;
    const title = p.name ? `${p.name} (${p.id})` : p.id;
    const mdl = p.effective_model || p.model || "";
    opts.push({
      value: String(p.id),
      label: mdl ? `${title} · ${mdl}` : title,
    });
  }
  return opts;
}

export function formatModelPresetMetaRows(preset, { isBuiltin = false } = {}) {
  if (!preset) return [];
  const formatApiLabel = (fmt) =>
    fmt === "anthropic"
      ? "Anthropic 原生 (/v1/messages)"
      : "OpenAI 兼容 (/v1/chat/completions)";
  const formatTtlLabel = (ttl) =>
    ttl === "1h" ? "1 小时 (1h)" : "5 分钟 (5m)";
  const rows = [];
  if (isBuiltin) {
    rows.push(["主对话模型", preset.model || "—"]);
    if (preset.fallback_model) {
      rows.push(["备用降级", preset.fallback_model]);
    }
    rows.push(["接口协议", formatApiLabel(preset.api_format || "openai")]);
    if ((preset.api_format || "openai") === "anthropic" || preset.prompt_cache_ttl === "1h") {
      rows.push(["缓存 TTL", formatTtlLabel(preset.prompt_cache_ttl || "5m")]);
    }
    rows.push(["接口地址", preset.base_url || "—"]);
    rows.push(["API 密钥", preset.has_api_key ? "已配置（全局）" : "未配置"]);
    rows.push([
      "推理强度",
      `常规: ${preset.default_effort || "不传"} / 深度: ${preset.high_effort || "不传"}`,
    ]);
    rows.push(["超时", `${preset.timeout_sec ?? 60}s`]);
    return rows;
  }
  const effModel = preset.effective_model || preset.model || "—";
  rows.push([
    "主对话模型",
    preset.inherits_model ? `${effModel}（继承全局）` : effModel,
  ]);
  if (preset.fallback_model) {
    rows.push(["备用降级", preset.fallback_model]);
  }
  const effFmt = preset.effective_api_format || preset.api_format || "openai";
  rows.push([
    "接口协议",
    preset.inherits_api_format
      ? `继承全局（${formatApiLabel(effFmt)}）`
      : formatApiLabel(effFmt),
  ]);
  if (effFmt === "anthropic" || preset.prompt_cache_ttl) {
    const effTtl =
      preset.effective_prompt_cache_ttl || preset.prompt_cache_ttl || "5m";
    rows.push([
      "缓存 TTL",
      preset.inherits_prompt_cache_ttl
        ? `继承全局（${formatTtlLabel(effTtl)}）`
        : formatTtlLabel(effTtl),
    ]);
  }
  rows.push([
    "接口地址",
    preset.inherits_base_url
      ? `继承全局（${preset.effective_base_url || "—"}）`
      : preset.base_url || "—",
  ]);
  rows.push([
    "API 密钥",
    preset.inherits_api_key
      ? preset.effective_has_api_key
        ? "继承全局密钥"
        : "继承全局（未配置）"
      : "独立密钥（已配置）",
  ]);
  rows.push([
    "推理强度",
    `常规: ${preset.default_effort || "不传"} / 深度: ${preset.effective_high_effort || preset.high_effort || "不传"}`,
  ]);
  const extras = [];
  if (preset.temperature != null) extras.push(`T=${preset.temperature}`);
  if (preset.max_tokens != null) extras.push(`max=${preset.max_tokens}`);
  if (preset.timeout_sec != null) extras.push(`${preset.timeout_sec}s`);
  if (extras.length > 0) {
    rows.push(["采样/限制", extras.join(" · ")]);
  }
  return rows;
}

function _populateSelectElement(selectEl, options, selectedValue) {
  if (!selectEl) return;
  selectEl.textContent = "";
  for (const opt of options) {
    const o = document.createElement("option");
    o.value = opt.value;
    o.textContent = opt.label;
    selectEl.appendChild(o);
  }
  selectEl.value = selectedValue || "";
}

export function syncChatModelPresetSelect() {
  const selectEl = els.chatModelPresetSelect;
  if (!selectEl) return;
  const isReplay = Boolean(state.chatReplayRunId);
  const sess = state.chatActiveSession;
  if (isReplay || !sess || !sess.session_key || !modelPresetsState.loaded) {
    selectEl.classList.add("hidden");
    return;
  }
  const opts = buildModelPresetSelectOptions(
    modelPresetsState.presets,
    modelPresetsState.defaultPresetId,
    { includeFollowDefault: true, followPrefix: "模型：跟随默认" }
  );
  const currentOverride =
    modelPresetsState.sessionPresetOverrides[sess.session_key] || "";
  _populateSelectElement(selectEl, opts, currentOverride);
  selectEl.classList.remove("hidden");
}

function _setModelPresetModalError(msg) {
  const mpEls = _getMpEls();
  if (!mpEls.modalError) return;
  if (msg) {
    mpEls.modalError.textContent = msg;
    mpEls.modalError.classList.remove("hidden");
  } else {
    mpEls.modalError.textContent = "";
    mpEls.modalError.classList.add("hidden");
  }
}

export function openModelPresetModal(preset = null) {
  const mpEls = _getMpEls();
  if (!mpEls.modal) return;
  const isEdit = Boolean(preset && preset.id);
  modelPresetsState.modalOpen = true;
  modelPresetsState.editingId = isEdit ? String(preset.id) : "";
  if (mpEls.modalTitle) {
    mpEls.modalTitle.textContent = isEdit
      ? `编辑模型预设 · ${preset.id}`
      : "新建模型预设";
  }
  if (mpEls.fieldId) {
    mpEls.fieldId.value = isEdit ? String(preset.id) : "";
    mpEls.fieldId.readOnly = isEdit;
    mpEls.fieldId.disabled = isEdit;
  }
  if (mpEls.fieldName) mpEls.fieldName.value = isEdit ? String(preset.name || "") : "";
  if (mpEls.fieldModel) mpEls.fieldModel.value = isEdit ? String(preset.model || "") : "";
  if (mpEls.fieldFallback)
    mpEls.fieldFallback.value = isEdit ? String(preset.fallback_model || "") : "";
  if (mpEls.fieldBaseUrl)
    mpEls.fieldBaseUrl.value = isEdit ? String(preset.base_url || "") : "";
  if (mpEls.fieldApiFormat)
    mpEls.fieldApiFormat.value = isEdit ? String(preset.api_format || "") : "";
  if (mpEls.fieldPromptCacheTtl)
    mpEls.fieldPromptCacheTtl.value = isEdit
      ? String(preset.prompt_cache_ttl || "")
      : "";
  if (mpEls.fieldApiKey)
    mpEls.fieldApiKey.value = isEdit ? String(preset.api_key || "") : "";
  if (mpEls.fieldDefaultEffort)
    mpEls.fieldDefaultEffort.value = isEdit
      ? String(preset.default_effort || "")
      : "";
  if (mpEls.fieldHighEffort)
    mpEls.fieldHighEffort.value = isEdit ? String(preset.high_effort || "") : "";
  if (mpEls.fieldTemperature)
    mpEls.fieldTemperature.value =
      isEdit && preset.temperature != null ? String(preset.temperature) : "";
  if (mpEls.fieldMaxTokens)
    mpEls.fieldMaxTokens.value =
      isEdit && preset.max_tokens != null ? String(preset.max_tokens) : "";
  if (mpEls.fieldTimeoutSec)
    mpEls.fieldTimeoutSec.value =
      isEdit && preset.timeout_sec != null ? String(preset.timeout_sec) : "";
  _setModelPresetModalError("");
  mpEls.modal.classList.remove("hidden");
  if (!isEdit && mpEls.fieldId) {
    mpEls.fieldId.focus();
  } else if (mpEls.fieldName) {
    mpEls.fieldName.focus();
  }
}

export function closeModelPresetModal() {
  const mpEls = _getMpEls();
  modelPresetsState.modalOpen = false;
  modelPresetsState.editingId = "";
  _setModelPresetModalError("");
  if (mpEls.modal) {
    mpEls.modal.classList.add("hidden");
  }
}

async function setDefaultModelPreset(presetId) {
  try {
    const res = await apiFetch("/api/model-presets/default", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset_id: presetId || "" }),
    });
    if (res.status === 401) {
      openAuthModal();
      return false;
    }
    const data = res.data || {};
    if (!res.ok) {
      showToast(data.detail || "设置默认模型预设失败", "danger");
      return false;
    }
    modelPresetsState.defaultPresetId = String(data.default_preset_id || "");
    renderModelPresetsPage();
    syncChatModelPresetSelect();
    showToast(
      modelPresetsState.defaultPresetId
        ? `主 Agent 默认模型已切换为「${modelPresetsState.defaultPresetId}」（热生效）`
        : "主 Agent 默认模型已恢复为全局默认（热生效）",
      "success"
    );
    return true;
  } catch (err) {
    showToast(`设置默认模型失败：${err.message || err}`, "danger");
    return false;
  }
}

async function setSessionModelPresetBinding(sessionKey, presetId) {
  try {
    const res = await apiFetch("/api/model-presets/binding", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_key: sessionKey,
        preset_id: presetId || "",
      }),
    });
    if (res.status === 401) {
      openAuthModal();
      renderModelPresetsPage();
      syncChatModelPresetSelect();
      return false;
    }
    const data = res.data || {};
    if (!res.ok) {
      showToast(data.detail || "更新会话模型绑定失败", "danger");
      renderModelPresetsPage();
      syncChatModelPresetSelect();
      return false;
    }
    modelPresetsState.sessionPresetOverrides = {
      ...(data.session_preset_overrides || {}),
    };
    const existing = modelPresetsState.availableSessions.find(
      (s) => s.session_key === data.session_key
    );
    if (existing) {
      existing.preset_id = String(data.preset_id || "");
    } else if (data.session_key && data.preset_id) {
      const [prefix, target] = String(data.session_key).split(":", 2);
      modelPresetsState.availableSessions.push({
        session_key: data.session_key,
        chat_type: prefix === "group" ? "group" : "private",
        group_id: prefix === "group" ? target : null,
        user_id: prefix === "private" ? target : null,
        display_name: prefix === "group" ? `群 ${target}` : target,
        preset_id: String(data.preset_id || ""),
      });
    }
    for (const p of modelPresetsState.presets) {
      const bound = Object.entries(modelPresetsState.sessionPresetOverrides)
        .filter(([, pid]) => pid === p.id)
        .map(([sk]) => sk);
      p.bound_sessions = bound;
      p.bound_count = bound.length;
    }
    renderModelPresetsPage();
    syncChatModelPresetSelect();
    showToast(
      data.preset_id
        ? `已将 ${data.session_key} 绑定到模型预设「${data.preset_id}」（热生效）`
        : `已恢复 ${data.session_key} 跟随主 Agent 默认模型`,
      "success"
    );
    return true;
  } catch (err) {
    showToast(`更新绑定失败：${err.message || err}`, "danger");
    renderModelPresetsPage();
    syncChatModelPresetSelect();
    return false;
  }
}

async function testModelPresetConnection(presetId) {
  const key = presetId || "default";
  if (modelPresetsState.testingIds.has(key)) return;
  modelPresetsState.testingIds.add(key);
  modelPresetsState.testResults.set(key, {
    pending: true,
    text: "正在发送连通性测试请求...",
  });
  renderModelPresetsPage();
  try {
    const res = await apiFetch(
      `/api/model-presets/${encodeURIComponent(key)}/test`,
      { method: "POST" }
    );
    if (res.status === 401) {
      openAuthModal();
      return;
    }
    const data = res.data || {};
    if (res.ok && data.ok) {
      const toolsPart =
        data.tools_ok === true
          ? " · 工具自检通过"
          : data.tools_ok === false
            ? ` · 工具自检失败${data.tools_hint ? `（${data.tools_hint}）` : data.tools_error ? `（${data.tools_error}）` : ""}`
            : "";
      modelPresetsState.testResults.set(key, {
        ok: data.tools_ok !== false,
        text: `连通成功 · ${data.model || ""} · ${data.latency_ms ?? 0}ms${data.reply_preview ? ` · 「${data.reply_preview}」` : ""}${toolsPart}`,
      });
    } else {
      modelPresetsState.testResults.set(key, {
        ok: false,
        text: `连通失败 · ${data.latency_ms ?? 0}ms · ${data.error || data.detail || "未知错误"}`,
      });
    }
  } catch (err) {
    modelPresetsState.testResults.set(key, {
      ok: false,
      text: `请求失败：${err.message || err}`,
    });
  } finally {
    modelPresetsState.testingIds.delete(key);
    renderModelPresetsPage();
  }
}

async function deleteModelPreset(presetId) {
  if (!presetId || presetId === "default") return;
  if (
    typeof window !== "undefined" &&
    typeof window.confirm === "function" &&
    !window.confirm(
      `确定删除模型预设「${presetId}」吗？引用它的默认设置或会话绑定将自动清理。`
    )
  ) {
    return;
  }
  try {
    const res = await apiFetch(
      `/api/model-presets/${encodeURIComponent(presetId)}`,
      { method: "DELETE" }
    );
    if (res.status === 401) {
      openAuthModal();
      return;
    }
    const data = res.data || {};
    if (!res.ok) {
      showToast(data.detail || "删除模型预设失败", "danger");
      return;
    }
    modelPresetsState.testResults.delete(presetId);
    await loadModelPresets();
    showToast(`已删除模型预设「${presetId}」（热生效）`, "success");
  } catch (err) {
    showToast(`删除失败：${err.message || err}`, "danger");
  }
}

function _buildModelPresetCard(preset, { isBuiltin = false } = {}) {
  const card = document.createElement("article");
  const isDefault = isBuiltin
    ? !modelPresetsState.defaultPresetId
    : modelPresetsState.defaultPresetId === preset.id;
  card.className = `mp-card${isDefault ? " is-default" : ""}`;
  card.dataset.presetId = preset.id;

  const head = document.createElement("div");
  head.className = "mp-card-head";
  const titleWrap = document.createElement("div");
  titleWrap.className = "mp-card-title-wrap";
  const title = document.createElement("h3");
  title.className = "mp-card-title";
  title.textContent = preset.name || preset.id;
  const idEl = document.createElement("span");
  idEl.className = "mp-card-id mono";
  idEl.textContent = isBuiltin ? "default（只读）" : preset.id;
  titleWrap.append(title, idEl);

  const badges = document.createElement("div");
  badges.className = "mp-card-badges";
  if (isBuiltin) {
    const b = document.createElement("span");
    b.className = "mp-badge mp-badge-builtin";
    b.textContent = "内置全局";
    badges.appendChild(b);
  }
  if (isDefault) {
    const b = document.createElement("span");
    b.className = "mp-badge mp-badge-primary";
    b.textContent = "当前主 Agent 默认";
    badges.appendChild(b);
  }
  const effProto = isBuiltin
    ? preset.api_format || "openai"
    : preset.effective_api_format || preset.api_format || "openai";
  const protoBadge = document.createElement("span");
  protoBadge.className = "mp-badge";
  protoBadge.textContent =
    effProto === "anthropic" ? "Anthropic 原生" : "OpenAI 兼容";
  badges.appendChild(protoBadge);
  if (!isBuiltin && Number(preset.bound_count || 0) > 0) {
    const b = document.createElement("span");
    b.className = "mp-badge";
    b.textContent = `已绑定 ${preset.bound_count} 个会话`;
    badges.appendChild(b);
  }
  head.append(titleWrap, badges);
  card.appendChild(head);

  const metaGrid = document.createElement("div");
  metaGrid.className = "mp-meta-grid";
  for (const [k, v] of formatModelPresetMetaRows(preset, { isBuiltin })) {
    const kEl = document.createElement("span");
    kEl.className = "mp-meta-key";
    kEl.textContent = k;
    const vEl = document.createElement("span");
    vEl.className = "mp-meta-val mono";
    vEl.textContent = String(v ?? "—");
    metaGrid.append(kEl, vEl);
  }
  card.appendChild(metaGrid);

  const testKey = isBuiltin ? "default" : preset.id;
  const testRes = modelPresetsState.testResults.get(testKey);
  if (testRes) {
    const box = document.createElement("div");
    box.className = `mp-test-result${testRes.pending ? "" : testRes.ok ? " is-ok" : " is-err"}`;
    box.textContent = testRes.text;
    card.appendChild(box);
  }

  const actions = document.createElement("div");
  actions.className = "mp-card-actions";

  const btnDef = document.createElement("button");
  btnDef.type = "button";
  btnDef.className = "btn btn-secondary btn-sm";
  btnDef.textContent = isDefault ? "已为主 Agent 默认" : "设为主 Agent 默认";
  btnDef.disabled = isDefault;
  btnDef.addEventListener("click", () => {
    void setDefaultModelPreset(isBuiltin ? "" : preset.id);
  });
  actions.appendChild(btnDef);

  const btnTest = document.createElement("button");
  btnTest.type = "button";
  btnTest.className = "btn btn-secondary btn-sm";
  btnTest.textContent = modelPresetsState.testingIds.has(testKey)
    ? "测试中..."
    : "测试连通";
  btnTest.disabled = modelPresetsState.testingIds.has(testKey);
  btnTest.addEventListener("click", () => {
    void testModelPresetConnection(testKey);
  });
  actions.appendChild(btnTest);

  if (!isBuiltin) {
    const btnEdit = document.createElement("button");
    btnEdit.type = "button";
    btnEdit.className = "btn btn-secondary btn-sm";
    btnEdit.textContent = "编辑";
    btnEdit.addEventListener("click", () => openModelPresetModal(preset));
    actions.appendChild(btnEdit);

    const btnDel = document.createElement("button");
    btnDel.type = "button";
    btnDel.className = "btn btn-danger btn-sm";
    btnDel.textContent = "删除";
    btnDel.addEventListener("click", () => {
      void deleteModelPreset(preset.id);
    });
    actions.appendChild(btnDel);
  }

  card.appendChild(actions);
  return card;
}

export function renderModelPresetsPage() {
  const mpEls = _getMpEls();
  if (mpEls.grid) {
    mpEls.grid.textContent = "";
    if (!modelPresetsState.loaded && modelPresetsState.loading) {
      const loading = document.createElement("div");
      loading.className = "loading-state";
      loading.textContent = "正在加载模型预设...";
      mpEls.grid.appendChild(loading);
    } else {
      if (modelPresetsState.builtinDefault) {
        mpEls.grid.appendChild(
          _buildModelPresetCard(modelPresetsState.builtinDefault, {
            isBuiltin: true,
          })
        );
      }
      for (const preset of modelPresetsState.presets) {
        mpEls.grid.appendChild(
          _buildModelPresetCard(preset, { isBuiltin: false })
        );
      }
    }
  }

  const selectOpts = buildModelPresetSelectOptions(
    modelPresetsState.presets,
    modelPresetsState.defaultPresetId,
    { includeFollowDefault: true }
  );
  if (mpEls.bindingPresetSelect) {
    const prevVal = mpEls.bindingPresetSelect.value;
    _populateSelectElement(mpEls.bindingPresetSelect, selectOpts, prevVal);
  }

  if (mpEls.sessionsList) {
    mpEls.sessionsList.textContent = "";
    const sessions = Array.isArray(modelPresetsState.availableSessions)
      ? modelPresetsState.availableSessions
      : [];
    if (sessions.length === 0) {
      const empty = document.createElement("div");
      empty.className = "loading-state";
      empty.textContent = "暂无历史群聊或私聊会话记录，可使用上方表单手动添加绑定。";
      mpEls.sessionsList.appendChild(empty);
    } else {
      for (const sess of sessions) {
        const row = document.createElement("div");
        row.className = "mp-session-row";
        row.dataset.sessionKey = sess.session_key;

        const info = document.createElement("div");
        info.className = "mp-session-info";
        const avatar = document.createElement("img");
        avatar.className = "mp-session-avatar";
        avatar.alt = sess.display_name || sess.session_key;
        const isGrp = sess.chat_type === "group";
        if (typeof bindAvatarImgSrc === "function") {
          bindAvatarImgSrc(
            avatar,
            isGrp ? "group" : "user",
            isGrp ? sess.group_id : sess.user_id
          );
        }
        const textWrap = document.createElement("div");
        textWrap.className = "mp-session-text";
        const nameEl = document.createElement("span");
        nameEl.className = "mp-session-name";
        nameEl.textContent = sess.display_name || sess.session_key;
        const keyEl = document.createElement("span");
        keyEl.className = "mp-session-key mono";
        keyEl.textContent = sess.session_key;
        textWrap.append(nameEl, keyEl);
        info.append(avatar, textWrap);

        const sel = document.createElement("select");
        sel.className = "select-input mp-session-select";
        sel.setAttribute(
          "aria-label",
          `为 ${sess.display_name || sess.session_key} 选择模型预设`
        );
        const curVal =
          modelPresetsState.sessionPresetOverrides[sess.session_key] || "";
        _populateSelectElement(sel, selectOpts, curVal);
        sel.addEventListener("change", () => {
          void setSessionModelPresetBinding(sess.session_key, sel.value);
        });

        row.append(info, sel);
        mpEls.sessionsList.appendChild(row);
      }
    }
  }
}

export async function loadModelPresets({ silent = false } = {}) {
  modelPresetsState.loading = true;
  if (!silent && !modelPresetsState.loaded) {
    renderModelPresetsPage();
  }
  try {
    const res = await apiFetch("/api/model-presets", { method: "GET" });
    if (res.status === 401) {
      if (!silent) openAuthModal();
      return false;
    }
    const data = res.data || {};
    if (!res.ok) {
      if (!silent) showToast(data.detail || "加载模型预设失败", "danger");
      return false;
    }
    modelPresetsState.builtinDefault = data.builtin_default || null;
    modelPresetsState.presets = Array.isArray(data.presets) ? data.presets : [];
    modelPresetsState.defaultPresetId = String(data.default_preset_id || "");
    modelPresetsState.sessionPresetOverrides = {
      ...(data.session_preset_overrides || {}),
    };
    modelPresetsState.availableSessions = Array.isArray(data.available_sessions)
      ? data.available_sessions
      : [];
    modelPresetsState.loaded = true;
    renderModelPresetsPage();
    syncChatModelPresetSelect();
    syncStickerCopilotModelSelect();
    return true;
  } catch (err) {
    if (!silent) {
      showToast(`加载模型预设失败：${err.message || err}`, "danger");
    }
    return false;
  } finally {
    modelPresetsState.loading = false;
  }
}

async function handleModelPresetFormSubmit(ev) {
  ev.preventDefault();
  const mpEls = _getMpEls();
  const isEdit = Boolean(modelPresetsState.editingId);
  const id = isEdit
    ? modelPresetsState.editingId
    : String(mpEls.fieldId?.value || "").trim();
  if (!id) {
    _setModelPresetModalError("请填写预设 ID（仅支持字母、数字、下划线或连字符）。");
    return;
  }
  const parseOptNum = (el) => {
    const raw = String(el?.value ?? "").trim();
    return raw === "" ? null : Number(raw);
  };
  const body = {
    id,
    name: String(mpEls.fieldName?.value || "").trim(),
    model: String(mpEls.fieldModel?.value || "").trim(),
    fallback_model: String(mpEls.fieldFallback?.value || "").trim(),
    base_url: String(mpEls.fieldBaseUrl?.value || "").trim(),
    api_format: String(mpEls.fieldApiFormat?.value || "").trim(),
    prompt_cache_ttl: String(mpEls.fieldPromptCacheTtl?.value || "").trim(),
    api_key: String(mpEls.fieldApiKey?.value || ""),
    default_effort: String(mpEls.fieldDefaultEffort?.value || "").trim(),
    high_effort: String(mpEls.fieldHighEffort?.value || "").trim(),
    temperature: parseOptNum(mpEls.fieldTemperature),
    max_tokens: parseOptNum(mpEls.fieldMaxTokens),
    timeout_sec: parseOptNum(mpEls.fieldTimeoutSec),
  };

  if (mpEls.modalSave) mpEls.modalSave.disabled = true;
  _setModelPresetModalError("");
  try {
    const url = isEdit
      ? `/api/model-presets/${encodeURIComponent(id)}`
      : "/api/model-presets";
    const res = await apiFetch(url, {
      method: isEdit ? "PUT" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (res.status === 401) {
      openAuthModal();
      return;
    }
    const data = res.data || {};
    if (!res.ok) {
      _setModelPresetModalError(data.detail || "保存模型预设失败");
      return;
    }
    closeModelPresetModal();
    await loadModelPresets();
    showToast(
      isEdit
        ? `已更新模型预设「${id}」（热生效）`
        : `已新建模型预设「${id}」（热生效）`,
      "success"
    );
  } catch (err) {
    _setModelPresetModalError(`保存失败：${err.message || err}`);
  } finally {
    if (mpEls.modalSave) mpEls.modalSave.disabled = false;
  }
}

function bindModelPresetsEvents() {
  if (modelPresetsState.eventsBound) return;
  modelPresetsState.eventsBound = true;
  const mpEls = _getMpEls();
  if (mpEls.btnNew) {
    mpEls.btnNew.addEventListener("click", () => openModelPresetModal(null));
  }
  if (mpEls.btnRefresh) {
    mpEls.btnRefresh.addEventListener("click", () => {
      void loadModelPresets();
    });
  }
  if (mpEls.modalCancel) {
    mpEls.modalCancel.addEventListener("click", () => closeModelPresetModal());
  }
  if (mpEls.modal) {
    mpEls.modal.addEventListener("click", (ev) => {
      if (ev.target === mpEls.modal) {
        closeModelPresetModal();
      }
    });
  }
  if (mpEls.form) {
    mpEls.form.addEventListener("submit", (ev) => {
      void handleModelPresetFormSubmit(ev);
    });
  }
  if (mpEls.bindingForm) {
    mpEls.bindingForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const scope = String(mpEls.bindingScope?.value || "group").trim();
      const target = String(mpEls.bindingTargetId?.value || "").trim();
      if (!target) {
        showToast("请输入目标群号或 QQ 号", "danger");
        return;
      }
      const presetId = String(mpEls.bindingPresetSelect?.value || "").trim();
      void setSessionModelPresetBinding(`${scope}:${target}`, presetId).then(
        (ok) => {
          if (ok && mpEls.bindingTargetId) {
            mpEls.bindingTargetId.value = "";
          }
        }
      );
    });
  }
  if (els.chatModelPresetSelect) {
    els.chatModelPresetSelect.addEventListener("change", () => {
      const sk = state.chatActiveSessionKey;
      if (!sk || state.chatReplayRunId) return;
      void setSessionModelPresetBinding(sk, els.chatModelPresetSelect.value);
    });
  }
}

/* ---------- Sticker Copilot Agent (PR #125) ---------- */

const STICKER_COPILOT_MAX_REFS = 100;
const STICKER_COPILOT_REF_STRIP_COLLAPSE_LIMIT = 8;
const STICKER_MENTION_RE = /(?<![A-Za-z0-9_])#(\d{1,12})\b/g;

export function computeStickerShiftRangeIds(renderedIds, anchorId, targetId) {
  if (!Array.isArray(renderedIds) || renderedIds.length === 0) {
    return Number.isSafeInteger(targetId) && targetId > 0 ? [targetId] : [];
  }
  const targetIdx = renderedIds.indexOf(targetId);
  if (targetIdx === -1) {
    return Number.isSafeInteger(targetId) && targetId > 0 ? [targetId] : [];
  }
  const anchorIdx = renderedIds.indexOf(anchorId);
  if (anchorIdx === -1) {
    return [targetId];
  }
  const start = Math.min(anchorIdx, targetIdx);
  const end = Math.max(anchorIdx, targetIdx);
  return renderedIds.slice(start, end + 1);
}

export function evaluateStickerCopilotStreamCompletion({
  receivedDone = false,
  receivedMessage = false,
  receivedError = false,
  aborted = false,
} = {}) {
  if (aborted || receivedDone || receivedMessage || receivedError) {
    return { unexpectedEof: false, message: "" };
  }
  return {
    unexpectedEof: true,
    message:
      "与服务器的连接意外中断，未收到完整回复。请点击「重试」或刷新当前会话查看结果。",
  };
}

export function shouldReplaceMessagesAfterCopilotEofRefresh(
  serverMsgs,
  prevMaxServerMsgId = 0
) {
  if (!Array.isArray(serverMsgs) || serverMsgs.length === 0) return false;
  const lastServer = serverMsgs[serverMsgs.length - 1];
  if (!lastServer || lastServer.role !== "assistant") return false;
  const lastId = Number(lastServer.id);
  return Number.isSafeInteger(lastId) && lastId > Number(prevMaxServerMsgId || 0);
}

export function splitStickerMentionTokens(text) {
  const raw = String(text ?? "");
  if (!raw) return [];
  const tokens = [];
  let lastIndex = 0;
  STICKER_MENTION_RE.lastIndex = 0;
  let match;
  while ((match = STICKER_MENTION_RE.exec(raw)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ type: "text", text: raw.slice(lastIndex, match.index) });
    }
    const id = Number(match[1]);
    if (Number.isSafeInteger(id) && id > 0) {
      tokens.push({ type: "sticker_ref", id, raw: match[0] });
    } else {
      tokens.push({ type: "text", text: match[0] });
    }
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < raw.length) {
    tokens.push({ type: "text", text: raw.slice(lastIndex) });
  }
  return tokens;
}

export function parseSseChunkBuffer(buffer) {
  const normalized = String(buffer ?? "").replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const events = [];
  for (const block of blocks) {
    if (!block.trim()) continue;
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith(":")) continue;
      const colonIdx = line.indexOf(":");
      const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
      let val = colonIdx === -1 ? "" : line.slice(colonIdx + 1);
      if (val.startsWith(" ")) val = val.slice(1);
      if (field === "event") {
        eventName = val || "message";
      } else if (field === "data") {
        dataLines.push(val);
      }
    }
    if (dataLines.length === 0) continue;
    const rawData = dataLines.join("\n");
    let parsed = rawData;
    try {
      parsed = JSON.parse(rawData);
    } catch {
      // keep raw string
    }
    events.push({ event: eventName, data: parsed });
  }
  return { events, remainder };
}

export function filterStickerMentionCandidates(stickers, query, limit = 8) {
  if (!Array.isArray(stickers) || stickers.length === 0) return [];
  const q = String(query ?? "").trim().toLowerCase();
  const maxItems = Math.max(1, Math.min(20, Number(limit) || 8));
  if (!q) return stickers.slice(0, maxItems);
  const idMatches = [];
  const textMatches = [];
  for (const s of stickers) {
    if (!s || typeof s !== "object") continue;
    const idStr = String(s.id ?? "");
    if (idStr.startsWith(q)) {
      idMatches.push(s);
      continue;
    }
    const hay = [
      s.description || "",
      s.ocr_text || "",
      s.category || "",
      ...(Array.isArray(s.emotion_tags) ? s.emotion_tags : []),
      ...(Array.isArray(s.usage_scenarios) ? s.usage_scenarios : []),
    ]
      .join(" ")
      .toLowerCase();
    if (hay.includes(q)) {
      textMatches.push(s);
    }
  }
  return [...idMatches, ...textMatches].slice(0, maxItems);
}

export function formatStickerCopilotProposalStatus(status) {
  const key = String(status || "pending").trim().toLowerCase();
  if (key === "applied") return { label: "已应用", cls: "is-applied" };
  if (key === "auto_applied") return { label: "已自动应用", cls: "is-applied" };
  if (key === "partial") return { label: "部分应用", cls: "is-partial" };
  if (key === "dismissed") return { label: "已忽略", cls: "is-dismissed" };
  if (key === "failed") return { label: "执行失败", cls: "is-failed" };
  return { label: "待确认", cls: "is-pending" };
}

function _appendStickerMentionNodes(parent, text, onRefClick, doc) {
  const tokens = splitStickerMentionTokens(text);
  for (const tok of tokens) {
    if (tok.type === "sticker_ref") {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "sticker-ref-link mono";
      btn.dataset.stickerId = String(tok.id);
      btn.textContent = `#${tok.id}`;
      btn.title = `定位表情包 #${tok.id}`;
      if (typeof onRefClick === "function") {
        btn.addEventListener("click", () => onRefClick(tok.id));
      }
      parent.appendChild(btn);
    } else {
      parent.appendChild(doc.createTextNode(tok.text));
    }
  }
}

function _appendCopilotInlineMarkdown(
  parent,
  text,
  { onRefClick = null, doc, allowBold = true } = {}
) {
  const src = String(text ?? "");
  if (!src) return;
  const inlineRe = allowBold
    ? /`([^`\n]+)`|\*\*((?:[^*\n]|\*(?!\*))+)\*\*/g
    : /`([^`\n]+)`/g;
  let lastIdx = 0;
  let match;
  while ((match = inlineRe.exec(src)) !== null) {
    if (match.index > lastIdx) {
      _appendStickerMentionNodes(
        parent,
        src.slice(lastIdx, match.index),
        onRefClick,
        doc
      );
    }
    if (match[1] !== undefined) {
      const codeEl = doc.createElement("code");
      codeEl.className = "sticker-md-code";
      codeEl.textContent = match[1];
      parent.appendChild(codeEl);
    } else if (allowBold && match[2] !== undefined) {
      const strongEl = doc.createElement("strong");
      strongEl.className = "sticker-md-strong";
      _appendCopilotInlineMarkdown(strongEl, match[2], {
        onRefClick,
        doc,
        allowBold: false,
      });
      parent.appendChild(strongEl);
    }
    lastIdx = inlineRe.lastIndex;
  }
  if (lastIdx < src.length) {
    _appendStickerMentionNodes(parent, src.slice(lastIdx), onRefClick, doc);
  }
}

function _parseMarkdownTableRow(line) {
  const trimmed = String(line ?? "").trim();
  if (!trimmed || !trimmed.includes("|")) return [];
  let inner = trimmed;
  if (inner.startsWith("|")) inner = inner.slice(1);
  if (inner.endsWith("|") && !inner.endsWith("\\|")) {
    inner = inner.slice(0, -1);
  }
  const cells = [];
  let cur = "";
  for (let idx = 0; idx < inner.length; idx += 1) {
    const ch = inner[idx];
    if (ch === "\\" && idx + 1 < inner.length && inner[idx + 1] === "|") {
      cur += "|";
      idx += 1;
      continue;
    }
    if (ch === "|") {
      cells.push(cur.trim());
      cur = "";
      continue;
    }
    cur += ch;
  }
  cells.push(cur.trim());
  return cells;
}

function _isMarkdownTableSeparator(line, expectedCols) {
  const trimmed = String(line ?? "").trim();
  if (!trimmed || !trimmed.includes("|")) return false;
  const cells = _parseMarkdownTableRow(trimmed);
  if (cells.length === 0 || cells.length !== expectedCols) return false;
  return cells.every((cell) => /^:?-{1,}:?$/.test(cell));
}

export function renderCopilotMarkdownContent(
  text,
  container,
  { onRefClick = null, doc = null } = {}
) {
  if (!container) return;
  const targetDoc =
    doc || container.ownerDocument || (typeof document !== "undefined" ? document : null);
  if (!targetDoc) return;
  container.textContent = "";
  const normalized = String(text ?? "").replace(/\r\n?/g, "\n");
  if (!normalized) return;

  const lines = normalized.split("\n");
  let activeList = null; // { tag: "ul" | "ol", el: HTMLElement }
  let paragraphLines = [];

  const flushParagraph = () => {
    if (paragraphLines.length === 0) return;
    const p = targetDoc.createElement("p");
    p.className = "sticker-md-p";
    paragraphLines.forEach((line, idx) => {
      if (idx > 0) p.appendChild(targetDoc.createElement("br"));
      _appendCopilotInlineMarkdown(p, line, { onRefClick, doc: targetDoc });
    });
    container.appendChild(p);
    paragraphLines = [];
  };

  const flushList = () => {
    if (!activeList) return;
    container.appendChild(activeList.el);
    activeList = null;
  };

  for (let i = 0; i < lines.length; i += 1) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushParagraph();
      flushList();
      continue;
    }

    if (trimmed.includes("|") && i + 1 < lines.length) {
      const headerCells = _parseMarkdownTableRow(trimmed);
      if (
        (headerCells.length >= 2 ||
          (headerCells.length === 1 && trimmed.startsWith("|"))) &&
        _isMarkdownTableSeparator(lines[i + 1], headerCells.length)
      ) {
        const bodyRows = [];
        let j = i + 2;
        while (j < lines.length) {
          const rowTrimmed = lines[j].trim();
          if (!rowTrimmed || !rowTrimmed.includes("|")) break;
          bodyRows.push(_parseMarkdownTableRow(rowTrimmed));
          j += 1;
        }
        if (bodyRows.length > 0) {
          flushParagraph();
          flushList();
          const wrap = targetDoc.createElement("div");
          wrap.className = "sticker-md-table-wrap";
          const table = targetDoc.createElement("table");
          table.className = "sticker-md-table";
          const thead = targetDoc.createElement("thead");
          const headTr = targetDoc.createElement("tr");
          for (const cellText of headerCells) {
            const th = targetDoc.createElement("th");
            _appendCopilotInlineMarkdown(th, cellText, {
              onRefClick,
              doc: targetDoc,
            });
            headTr.appendChild(th);
          }
          thead.appendChild(headTr);
          table.appendChild(thead);

          const tbody = targetDoc.createElement("tbody");
          for (const rowCells of bodyRows) {
            const tr = targetDoc.createElement("tr");
            for (let c = 0; c < headerCells.length; c += 1) {
              const td = targetDoc.createElement("td");
              _appendCopilotInlineMarkdown(td, rowCells[c] ?? "", {
                onRefClick,
                doc: targetDoc,
              });
              tr.appendChild(td);
            }
            tbody.appendChild(tr);
          }
          table.appendChild(tbody);
          wrap.appendChild(table);
          container.appendChild(wrap);
          i = j - 1;
          continue;
        }
      }
    }

    const headingMatch = /^(#{1,3})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      flushParagraph();
      flushList();
      const level = headingMatch[1].length;
      const hEl = targetDoc.createElement(level >= 3 ? "h5" : "h4");
      hEl.className = level >= 3 ? "sticker-md-h3" : "sticker-md-h2";
      _appendCopilotInlineMarkdown(hEl, headingMatch[2], {
        onRefClick,
        doc: targetDoc,
      });
      container.appendChild(hEl);
      continue;
    }

    const ulMatch = /^\s*[-*•]\s+(.+)$/.exec(rawLine);
    if (ulMatch) {
      flushParagraph();
      if (!activeList || activeList.tag !== "ul") {
        flushList();
        const ul = targetDoc.createElement("ul");
        ul.className = "sticker-md-list";
        activeList = { tag: "ul", el: ul };
      }
      const li = targetDoc.createElement("li");
      _appendCopilotInlineMarkdown(li, ulMatch[1], {
        onRefClick,
        doc: targetDoc,
      });
      activeList.el.appendChild(li);
      continue;
    }

    const olMatch = /^\s*\d+[.)]\s+(.+)$/.exec(rawLine);
    if (olMatch) {
      flushParagraph();
      if (!activeList || activeList.tag !== "ol") {
        flushList();
        const ol = targetDoc.createElement("ol");
        ol.className = "sticker-md-list";
        activeList = { tag: "ol", el: ol };
      }
      const li = targetDoc.createElement("li");
      _appendCopilotInlineMarkdown(li, olMatch[1], {
        onRefClick,
        doc: targetDoc,
      });
      activeList.el.appendChild(li);
      continue;
    }

    flushList();
    paragraphLines.push(rawLine);
  }

  flushParagraph();
  flushList();
}

export function renderStickerTextWithMentionsDom(container, text, onMentionClick) {
  if (!container) return;
  container.textContent = "";
  const lines = String(text ?? "").split("\n");
  lines.forEach((line, lineIdx) => {
    if (lineIdx > 0) {
      container.appendChild(document.createElement("br"));
    }
    _appendStickerMentionNodes(container, line, onMentionClick, document);
  });
}

export const STICKER_COPILOT_W_KEY = "spectra_sticker_copilot_w";
export const STICKER_COPILOT_W_DEFAULT = 388;
export const STICKER_COPILOT_W_MIN = 320;
export const STICKER_COPILOT_W_MAX = 780;
export const STICKER_LIBRARY_MIN_W = 320;
export const STICKER_RESIZER_W = 16;
export const STICKER_COPILOT_RESIZE_STEP = 24;
export const STICKER_COPILOT_OVERLAY_BREAKPOINT = 1100;

export function computeStickerCopilotMaxWidth(workspaceWidth) {
  const wsW = Number(workspaceWidth);
  if (!Number.isFinite(wsW) || wsW <= 0) {
    return STICKER_COPILOT_W_MAX;
  }
  const maxByWorkspace = wsW - STICKER_LIBRARY_MIN_W - STICKER_RESIZER_W;
  return Math.round(
    Math.min(STICKER_COPILOT_W_MAX, Math.max(240, maxByWorkspace))
  );
}

export function clampStickerCopilotWidth(desiredPx, workspaceWidth) {
  const rawDesired = Number(desiredPx);
  const desired = Number.isFinite(rawDesired)
    ? rawDesired
    : STICKER_COPILOT_W_DEFAULT;
  const wsW = Number(workspaceWidth);
  if (!Number.isFinite(wsW) || wsW <= 0) {
    return Math.round(
      Math.max(STICKER_COPILOT_W_MIN, Math.min(STICKER_COPILOT_W_MAX, desired))
    );
  }
  const maxByWorkspace = wsW - STICKER_LIBRARY_MIN_W - STICKER_RESIZER_W;
  const maxW = Math.min(STICKER_COPILOT_W_MAX, maxByWorkspace);
  if (maxW < STICKER_COPILOT_W_MIN) {
    return Math.round(Math.max(240, maxW));
  }
  return Math.round(
    Math.max(STICKER_COPILOT_W_MIN, Math.min(maxW, desired))
  );
}

export function createStickerCopilotResizerController({
  workspace,
  panel = null,
  resizer,
  storage = typeof localStorage !== "undefined" ? localStorage : null,
  win = typeof window !== "undefined" ? window : null,
  doc = typeof document !== "undefined" ? document : null,
  ResizeObserverCtor =
    typeof ResizeObserver !== "undefined" ? ResizeObserver : null,
} = {}) {
  let preferredW = STICKER_COPILOT_W_DEFAULT;
  try {
    const raw = storage?.getItem(STICKER_COPILOT_W_KEY);
    const parsed = Number.parseInt(raw || "", 10);
    if (Number.isFinite(parsed)) {
      preferredW = clampStickerCopilotWidth(parsed, 0);
    }
  } catch {
    // ignore storage errors
  }

  const getWorkspaceWidth = () => {
    const w = workspace ? Number(workspace.clientWidth) : 0;
    return Number.isFinite(w) && w > 0 ? w : 0;
  };

  const isOverlayViewport = () => {
    const innerW = win ? Number(win.innerWidth) : 0;
    return (
      Number.isFinite(innerW) &&
      innerW > 0 &&
      innerW <= STICKER_COPILOT_OVERLAY_BREAKPOINT
    );
  };

  const readCurrentRenderedWidth = () => {
    if (panel && typeof panel.getBoundingClientRect === "function") {
      const rectW = Number(panel.getBoundingClientRect().width);
      if (Number.isFinite(rectW) && rectW > 0) return Math.round(rectW);
    }
    if (workspace) {
      const inlineRaw = workspace.style?.getPropertyValue?.("--sticker-copilot-w");
      const computedRaw =
        !inlineRaw && typeof getComputedStyle === "function"
          ? getComputedStyle(workspace).getPropertyValue("--sticker-copilot-w")
          : "";
      const parsed = Number.parseFloat(inlineRaw || computedRaw || "");
      if (Number.isFinite(parsed) && parsed > 0) return Math.round(parsed);
    }
    return preferredW;
  };

  const applyWidth = (
    desiredPx,
    { persist = false, updatePreferred = false } = {}
  ) => {
    const wsW = getWorkspaceWidth();
    const effectiveW = clampStickerCopilotWidth(desiredPx, wsW);
    const maxW = computeStickerCopilotMaxWidth(wsW);
    if (workspace && typeof workspace.style?.setProperty === "function") {
      workspace.style.setProperty("--sticker-copilot-w", `${effectiveW}px`);
    }
    if (resizer && typeof resizer.setAttribute === "function") {
      resizer.setAttribute("aria-valuenow", String(effectiveW));
      resizer.setAttribute("aria-valuemax", String(maxW));
    }
    if (updatePreferred) {
      preferredW = effectiveW;
    }
    if (persist) {
      try {
        storage?.setItem(STICKER_COPILOT_W_KEY, String(effectiveW));
      } catch {
        // ignore storage errors
      }
    }
    return effectiveW;
  };

  let activeDragCleanup = null;
  const abortActiveDrag = () => {
    if (typeof activeDragCleanup === "function") {
      const cleanup = activeDragCleanup;
      activeDragCleanup = null;
      cleanup();
    }
  };

  const resetToDefault = () => {
    abortActiveDrag();
    preferredW = STICKER_COPILOT_W_DEFAULT;
    try {
      storage?.removeItem(STICKER_COPILOT_W_KEY);
    } catch {
      // ignore storage errors
    }
    return applyWidth(STICKER_COPILOT_W_DEFAULT, {
      persist: false,
      updatePreferred: false,
    });
  };

  let lastObservedWidth = getWorkspaceWidth();
  const reclamp = () => {
    if (isOverlayViewport()) {
      abortActiveDrag();
      return null;
    }
    const wsW = getWorkspaceWidth();
    if (wsW <= 0) return null;
    lastObservedWidth = wsW;
    return applyWidth(preferredW, { persist: false, updatePreferred: false });
  };

  // Apply initial width from saved preference (without overwriting storage).
  applyWidth(preferredW, { persist: false, updatePreferred: false });

  const onDblClick = () => {
    resetToDefault();
  };

  const onKeyDown = (ev) => {
    if (isOverlayViewport()) return;
    if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      const baseW = readCurrentRenderedWidth();
      applyWidth(baseW + STICKER_COPILOT_RESIZE_STEP, {
        persist: true,
        updatePreferred: true,
      });
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      const baseW = readCurrentRenderedWidth();
      applyWidth(baseW - STICKER_COPILOT_RESIZE_STEP, {
        persist: true,
        updatePreferred: true,
      });
    } else if (ev.key === "Home") {
      ev.preventDefault();
      resetToDefault();
    }
  };

  const onPointerDown = (ev) => {
    if (ev.button !== 0 || isOverlayViewport()) return;
    abortActiveDrag();
    ev.preventDefault();
    const startX = ev.clientX;
    const startW = readCurrentRenderedWidth();
    let latestW = startW;
    let moved = false;
    let finished = false;
    resizer.classList.add("is-dragging");
    if (doc?.body?.classList) {
      doc.body.classList.add("is-chat-resizing");
    }
    if (typeof resizer.setPointerCapture === "function") {
      try {
        resizer.setPointerCapture(ev.pointerId);
      } catch {
        // ignore invalid synthetic pointerId
      }
    }
    const onMove = (moveEv) => {
      if (isOverlayViewport()) {
        abortActiveDrag();
        return;
      }
      const dx = moveEv.clientX - startX;
      if (Math.abs(dx) > 0) moved = true;
      latestW = applyWidth(startW - dx, {
        persist: false,
        updatePreferred: false,
      });
    };
    const finish = (shouldPersist) => {
      if (finished) return;
      finished = true;
      activeDragCleanup = null;
      resizer.classList.remove("is-dragging");
      if (doc?.body?.classList) {
        doc.body.classList.remove("is-chat-resizing");
      }
      resizer.removeEventListener("pointermove", onMove);
      resizer.removeEventListener("pointerup", onUp);
      resizer.removeEventListener("pointercancel", onCancel);
      resizer.removeEventListener("lostpointercapture", onCancel);
      if (shouldPersist && moved) {
        applyWidth(latestW, { persist: true, updatePreferred: true });
      }
    };
    const onUp = () => finish(true);
    const onCancel = () => finish(false);
    activeDragCleanup = () => finish(false);
    resizer.addEventListener("pointermove", onMove);
    resizer.addEventListener("pointerup", onUp);
    resizer.addEventListener("pointercancel", onCancel);
    resizer.addEventListener("lostpointercapture", onCancel);
  };

  if (resizer) {
    resizer.addEventListener("dblclick", onDblClick);
    resizer.addEventListener("keydown", onKeyDown);
    resizer.addEventListener("pointerdown", onPointerDown);
  }

  let resizeObserver = null;
  if (workspace && typeof ResizeObserverCtor === "function") {
    resizeObserver = new ResizeObserverCtor(() => {
      if (isOverlayViewport()) {
        abortActiveDrag();
        return;
      }
      const nextW = getWorkspaceWidth();
      if (nextW <= 0 || nextW === lastObservedWidth) return;
      lastObservedWidth = nextW;
      applyWidth(preferredW, { persist: false, updatePreferred: false });
    });
    resizeObserver.observe(workspace);
  }

  return {
    getPreferredWidth: () => preferredW,
    reclamp,
    abortActiveDrag,
    resetToDefault,
    destroy: () => {
      abortActiveDrag();
      if (resizeObserver && typeof resizeObserver.disconnect === "function") {
        resizeObserver.disconnect();
      }
      if (resizer) {
        resizer.removeEventListener("dblclick", onDblClick);
        resizer.removeEventListener("keydown", onKeyDown);
        resizer.removeEventListener("pointerdown", onPointerDown);
      }
    },
  };
}

const stickerCopilotState = {
  open: true,
  loaded: false,
  loading: false,
  readOnly: false,
  eventsBound: false,
  resizerController: null,
  sessions: [],
  activeSessionId: "",
  activeSession: null,
  messages: [],
  draftModelPresetId: "",
  draftAutoApply: false,
  referencedIds: [],
  streaming: false,
  abortController: null,
  liveSteps: [],
  liveAssistantEl: null,
  mentionOpen: false,
  mentionStart: -1,
  mentionCandidates: [],
  mentionActiveIdx: 0,
  expandedMsgRefIds: new Set(),
  proposalUi: new Map(), // proposal_id -> { selectedIds: Set, editingIds: Set, editedPatches: Map, editedDrafts: Map, editErrors: Map, busy: boolean, error: string }
};

function _getCopilotEls() {
  if (typeof document === "undefined") return {};
  return {
    workspace: document.getElementById("sticker-workspace"),
    resizer: document.getElementById("sticker-copilot-resizer"),
    panel: document.getElementById("sticker-copilot-panel"),
    toggleBtn: document.getElementById("btn-sticker-copilot-toggle"),
    closeBtn: document.getElementById("sticker-copilot-close"),
    sessionSelect: document.getElementById("sticker-copilot-session-select"),
    newBtn: document.getElementById("sticker-copilot-new-btn"),
    deleteBtn: document.getElementById("sticker-copilot-delete-btn"),
    modelSelect: document.getElementById("sticker-copilot-model-select"),
    autoApply: document.getElementById("sticker-copilot-auto-apply"),
    messages: document.getElementById("sticker-copilot-messages"),
    refsBar: document.getElementById("sticker-copilot-refs"),
    mentionPopup: document.getElementById("sticker-copilot-mention-popup"),
    input: document.getElementById("sticker-copilot-input"),
    status: document.getElementById("sticker-copilot-status"),
    sendBtn: document.getElementById("sticker-copilot-send"),
    stopBtn: document.getElementById("sticker-copilot-stop"),
  };
}

function _getProposalUiState(proposal) {
  const pid = String(proposal?.proposal_id || "");
  let st = stickerCopilotState.proposalUi.get(pid);
  if (!st) {
    const items = Array.isArray(proposal?.items) ? proposal.items : [];
    st = {
      selectedIds: new Set(items.map((it) => Number(it.id)).filter((n) => n > 0)),
      editingIds: new Set(),
      editedPatches: new Map(),
      editedDrafts: new Map(),
      editErrors: new Map(),
      busy: false,
      error: "",
    };
    stickerCopilotState.proposalUi.set(pid, st);
  }
  return st;
}

function setStickerCopilotOpen(open) {
  const next = Boolean(open);
  stickerCopilotState.open = next;
  const ui = _getCopilotEls();
  if (ui.panel) ui.panel.classList.toggle("hidden", !next);
  if (ui.workspace) ui.workspace.classList.toggle("is-copilot-collapsed", !next);
  if (ui.toggleBtn) {
    ui.toggleBtn.setAttribute("aria-expanded", next ? "true" : "false");
    ui.toggleBtn.classList.toggle("btn-primary", next);
    ui.toggleBtn.classList.toggle("btn-secondary", !next);
  }
  if (!next) {
    stickerCopilotState.resizerController?.abortActiveDrag();
  } else {
    stickerCopilotState.resizerController?.reclamp();
  }
  if (next && !stickerCopilotState.loaded) {
    void ensureStickerCopilotLoaded();
  }
}

function _findStickerById(stickerId) {
  const id = Number(stickerId);
  if (!Number.isSafeInteger(id) || id <= 0) return null;
  return state.stickers.find((s) => Number(s.id) === id) || null;
}

function focusStickerCardById(stickerId) {
  const id = Number(stickerId);
  if (!Number.isSafeInteger(id) || id <= 0) return;
  const idx = state.stickers.findIndex((s) => Number(s.id) === id);
  if (idx === -1) {
    showToast(
      `表情包 #${id} 不在当前筛选结果中，可清空筛选条件后查看。`,
      "info",
      3500
    );
    return;
  }
  while (state.stickerRenderedCount <= idx && state.stickerRenderedCount < state.stickers.length) {
    appendMoreStickers();
  }
  const card = els.stickerGrid?.querySelector(
    `.sticker-card[data-sticker-id="${id}"]`
  );
  if (!card) {
    showToast(`未能在网格中定位表情包 #${id}。`, "warning");
    return;
  }
  if (typeof card.scrollIntoView === "function") {
    card.scrollIntoView({ behavior: "smooth", block: "center" });
  }
  card.classList.remove("is-copilot-highlight");
  void card.offsetWidth;
  card.classList.add("is-copilot-highlight");
  setTimeout(() => {
    card.classList.remove("is-copilot-highlight");
  }, 2400);
}

function quoteStickersToCopilot(ids, { focus = true } = {}) {
  if (!Array.isArray(ids) || ids.length === 0) return;
  let added = 0;
  for (const rawId of ids) {
    const id = Number(rawId);
    if (!Number.isSafeInteger(id) || id <= 0) continue;
    if (stickerCopilotState.referencedIds.includes(id)) continue;
    if (stickerCopilotState.referencedIds.length >= STICKER_COPILOT_MAX_REFS) {
      showToast(`单次最多引用 ${STICKER_COPILOT_MAX_REFS} 张表情包。`, "warning");
      break;
    }
    stickerCopilotState.referencedIds.push(id);
    added += 1;
  }
  setStickerCopilotOpen(true);
  renderStickerCopilotRefsBar();
  if (focus) {
    const ui = _getCopilotEls();
    ui.input?.focus();
  }
  if (added > 0) {
    showToast(`已引用 ${added} 张表情包到右侧助手。`, "info", 2000);
  }
}

function renderStickerCopilotRefsBar() {
  const ui = _getCopilotEls();
  if (!ui.refsBar) return;
  const refs = stickerCopilotState.referencedIds;
  ui.refsBar.textContent = "";
  ui.refsBar.classList.toggle("hidden", refs.length === 0);
  if (refs.length === 0) return;

  const visibleRefs = refs.slice(0, STICKER_COPILOT_REF_STRIP_COLLAPSE_LIMIT);
  const hiddenCount = Math.max(0, refs.length - visibleRefs.length);

  for (const id of visibleRefs) {
    const sticker = _findStickerById(id);
    const chip = document.createElement("span");
    chip.className = "sticker-copilot-ref-chip";
    const img = document.createElement("img");
    img.className = "sticker-copilot-ref-thumb";
    img.alt = `#${id}`;
    bindStickerImageSrc(img, id, {
      preview: true,
      imageV: sticker?.image_v || "",
    });
    const label = document.createElement("span");
    label.className = "mono";
    label.textContent = `#${id}`;
    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "sticker-copilot-ref-remove";
    rmBtn.textContent = "×";
    rmBtn.title = `移除引用 #${id}`;
    rmBtn.setAttribute("aria-label", `移除引用 #${id}`);
    rmBtn.addEventListener("click", () => {
      stickerCopilotState.referencedIds = stickerCopilotState.referencedIds.filter(
        (x) => x !== id
      );
      renderStickerCopilotRefsBar();
    });
    chip.append(img, label, rmBtn);
    ui.refsBar.appendChild(chip);
  }

  if (hiddenCount > 0) {
    const moreChip = document.createElement("span");
    moreChip.className = "sticker-copilot-ref-chip sticker-copilot-ref-more";
    moreChip.textContent = `+${hiddenCount} 张`;
    moreChip.title = `共已引用 ${refs.length} 张表情包`;
    ui.refsBar.appendChild(moreChip);
  }

  if (refs.length > 1) {
    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "sticker-copilot-ref-clear";
    clearBtn.textContent = "清空引用";
    clearBtn.addEventListener("click", () => {
      stickerCopilotState.referencedIds = [];
      renderStickerCopilotRefsBar();
    });
    ui.refsBar.appendChild(clearBtn);
  }
}

function syncStickerCopilotModelSelect() {
  const ui = _getCopilotEls();
  if (!ui.modelSelect) return;
  const currentVal = stickerCopilotState.activeSession
    ? String(stickerCopilotState.activeSession.model_preset_id || "")
    : String(stickerCopilotState.draftModelPresetId || "");
  ui.modelSelect.textContent = "";
  const defOpt = document.createElement("option");
  defOpt.value = "";
  const defaultModelName =
    modelPresetsState.builtinDefault?.model || "主 Agent 模型";
  defOpt.textContent = `跟随主模型 (${defaultModelName})`;
  ui.modelSelect.appendChild(defOpt);
  for (const preset of modelPresetsState.presets || []) {
    const opt = document.createElement("option");
    opt.value = preset.id;
    const displayName = preset.name ? `${preset.name} (${preset.model || preset.id})` : `${preset.id} (${preset.model || ""})`;
    opt.textContent = displayName;
    ui.modelSelect.appendChild(opt);
  }
  ui.modelSelect.value = currentVal;
}

function syncStickerCopilotControlsDom() {
  const ui = _getCopilotEls();
  if (ui.sessionSelect) {
    ui.sessionSelect.textContent = "";
    if (stickerCopilotState.sessions.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "暂无历史会话（发送即新建）";
      ui.sessionSelect.appendChild(opt);
    } else {
      for (const sess of stickerCopilotState.sessions) {
        const opt = document.createElement("option");
        opt.value = sess.session_id;
        opt.textContent = sess.title || "新对话";
        ui.sessionSelect.appendChild(opt);
      }
      ui.sessionSelect.value = stickerCopilotState.activeSessionId || "";
    }
    ui.sessionSelect.disabled = stickerCopilotState.streaming;
  }
  syncStickerCopilotModelSelect();
  if (ui.modelSelect) {
    ui.modelSelect.disabled = stickerCopilotState.streaming || stickerCopilotState.readOnly;
  }
  if (ui.autoApply) {
    ui.autoApply.checked = stickerCopilotState.activeSession
      ? Boolean(stickerCopilotState.activeSession.auto_apply)
      : Boolean(stickerCopilotState.draftAutoApply);
    ui.autoApply.disabled = stickerCopilotState.streaming || stickerCopilotState.readOnly;
  }
  if (ui.newBtn) {
    ui.newBtn.disabled = stickerCopilotState.streaming || stickerCopilotState.readOnly;
  }
  if (ui.deleteBtn) {
    ui.deleteBtn.disabled =
      stickerCopilotState.streaming ||
      stickerCopilotState.readOnly ||
      !stickerCopilotState.activeSessionId;
  }
  if (ui.sendBtn) {
    ui.sendBtn.classList.toggle("hidden", stickerCopilotState.streaming);
    ui.sendBtn.disabled = stickerCopilotState.readOnly;
  }
  if (ui.stopBtn) {
    ui.stopBtn.classList.toggle("hidden", !stickerCopilotState.streaming);
  }
  if (ui.input) {
    ui.input.disabled = stickerCopilotState.readOnly;
  }
  syncStickerBatchBarDom();
}

function _applyUpdatedStickersToGrid(updatedStickers, categories = null) {
  invalidateStickerLoads();
  let changed = false;
  if (Array.isArray(updatedStickers) && updatedStickers.length > 0) {
    const res = applyStickerAiUpdatesInPlace(
      state.stickers,
      updatedStickers,
      getStickerFilterSnapshot()
    );
    state.stickers = res.stickers;
    for (const removedId of res.removedIds || []) {
      state.stickerSelectedIds.delete(removedId);
    }
    changed = true;
  }
  let needsReload = false;
  if (Array.isArray(categories)) {
    needsReload = Boolean(applyStickerCategoriesFromResponse(categories));
    changed = true;
  }
  if (changed) {
    renderStickersView({ keepRenderedCount: true });
  }
  if (needsReload) {
    void loadStickers({ silent: true });
  }
}

function syncStickersFromCopilotPayload(payload) {
  if (!payload || typeof payload !== "object") return;
  invalidateStickerLoads();
  let changed = false;
  if (Array.isArray(payload.stickers) && payload.stickers.length > 0) {
    const res = applyStickerAiUpdatesInPlace(
      state.stickers,
      payload.stickers,
      getStickerFilterSnapshot()
    );
    state.stickers = res.stickers;
    for (const removedId of res.removedIds || []) {
      state.stickerSelectedIds.delete(removedId);
    }
    changed = true;
  }
  if (Array.isArray(payload.deleted_ids) && payload.deleted_ids.length > 0) {
    const delSet = new Set(payload.deleted_ids.map((x) => Number(x)));
    state.stickers = state.stickers.filter((s) => !delSet.has(Number(s.id)));
    for (const sid of delSet) {
      state.stickerSelectedIds.delete(sid);
      revokeStickerImageCacheById(sid);
    }
    stickerCopilotState.referencedIds = stickerCopilotState.referencedIds.filter(
      (sid) => !delSet.has(sid)
    );
    renderStickerCopilotRefsBar();
    changed = true;
  }
  let needsReload = false;
  if (Array.isArray(payload.categories)) {
    needsReload = Boolean(applyStickerCategoriesFromResponse(payload.categories));
    changed = true;
  }
  if (
    typeof payload.auto_collect_daily_used === "number" &&
    Number.isFinite(payload.auto_collect_daily_used)
  ) {
    state.stickerAutoCollectDailyUsed = payload.auto_collect_daily_used;
    changed = true;
  }
  if (changed) {
    renderStickersView({ keepRenderedCount: true });
  }
  if (needsReload) {
    void loadStickers({ silent: true });
  }
}

function _buildCopilotStepsEl(steps, { open = false } = {}) {
  if (!Array.isArray(steps) || steps.length === 0) return null;
  const details = document.createElement("details");
  details.className = "sticker-copilot-steps";
  if (open) details.open = true;

  const summary = document.createElement("summary");
  summary.className = "sticker-copilot-steps-summary";
  const runningCount = steps.filter((s) => s.status === "running").length;
  summary.textContent =
    runningCount > 0
      ? `正在执行工具 (${steps.length} 步)...`
      : `已执行 ${steps.length} 个工具步骤`;
  details.appendChild(summary);

  const list = document.createElement("div");
  list.className = "sticker-copilot-steps-list";
  for (const step of steps) {
    const row = document.createElement("div");
    row.className = `sticker-copilot-step-row is-${step.status || "done"}`;
    const dot = document.createElement("span");
    dot.className = "sticker-copilot-step-dot";
    dot.textContent =
      step.status === "running" ? "⏳" : step.status === "error" ? "✕" : "✓";
    const text = document.createElement("span");
    text.className = "sticker-copilot-step-text";
    text.textContent = step.summary || step.tool || "工具调用";
    row.append(dot, text);
    if (typeof step.duration_ms === "number" && step.status !== "running") {
      const dur = document.createElement("span");
      dur.className = "sticker-copilot-step-dur mono";
      dur.textContent = `${Math.round(step.duration_ms)}ms`;
      row.appendChild(dur);
    }
    list.appendChild(row);
  }
  details.appendChild(list);
  return details;
}

function _buildCopilotDiffList(before, patch) {
  const list = document.createElement("div");
  list.className = "sticker-copilot-diff-list";
  const entries = buildStickerAiDiffEntries(before, patch);
  for (const entry of entries) {
    const row = document.createElement("div");
    row.className = "sticker-copilot-diff-row";
    const label = document.createElement("span");
    label.className = "sticker-copilot-diff-label";
    label.textContent = entry.label;
    const beforeEl = document.createElement("span");
    beforeEl.className = "sticker-copilot-diff-before";
    beforeEl.textContent = entry.beforeText;
    const arrow = document.createElement("span");
    arrow.className = "sticker-copilot-diff-arrow";
    arrow.textContent = "→";
    const afterEl = document.createElement("span");
    afterEl.className = "sticker-copilot-diff-after";
    afterEl.textContent = entry.afterText;
    row.append(label, beforeEl, arrow, afterEl);
    list.appendChild(row);
  }
  return list;
}

function _buildCopilotInlineEditor(proposal, item, propUi, onDraftChange) {
  const sid = Number(item.id);
  const editor = document.createElement("div");
  editor.className = `sticker-copilot-inline-editor${
    propUi.editingIds.has(sid) ? "" : " hidden"
  }`;

  const draft = resolveStickerAiCardDraftValues(
    item,
    propUi.editedPatches,
    propUi.editedDrafts
  );
  const inputs = {};
  const fieldDefs = [
    { key: "description", draftKey: "description", label: "描述 (≤80)" },
    { key: "category", draftKey: "category", label: "分类 (≤24)" },
    { key: "ocr_text", draftKey: "ocr_text", label: "配字 (≤120)" },
    {
      key: "emotion_tags",
      draftKey: "emotion_tags_text",
      label: "情绪标签 (≤6, 逗号分隔)",
    },
    {
      key: "usage_scenarios",
      draftKey: "usage_scenarios_text",
      label: "使用场景 (≤5, 逗号分隔)",
    },
  ];

  const errBox = document.createElement("div");
  errBox.className = "sticker-copilot-inline-error hidden";

  const syncErr = (errors) => {
    errBox.textContent = errors.length > 0 ? errors.join("；") : "";
    errBox.classList.toggle("hidden", errors.length === 0);
  };

  for (const def of fieldDefs) {
    const wrap = document.createElement("label");
    wrap.className = "sticker-copilot-inline-field";
    const lbl = document.createElement("span");
    lbl.className = "sticker-copilot-inline-label";
    lbl.textContent = def.label;
    const inp = document.createElement("input");
    inp.type = "text";
    inp.className = "text-input sticker-copilot-inline-input";
    inp.value = draft[def.draftKey] || "";
    inp.addEventListener("input", () => {
      const rawDraft = {
        description: inputs.description.value,
        category: inputs.category.value,
        ocr_text: inputs.ocr_text.value,
        emotion_tags: inputs.emotion_tags.value,
        usage_scenarios: inputs.usage_scenarios.value,
      };
      const { patch, errors } = buildEditedStickerAiPatch(
        item.before || {},
        rawDraft
      );
      propUi.editedDrafts.set(sid, rawDraft);
      propUi.editedPatches.set(sid, patch);
      if (errors.length > 0) {
        propUi.editErrors.set(sid, errors);
      } else {
        propUi.editErrors.delete(sid);
      }
      syncErr(errors);
      onDraftChange();
    });
    inputs[def.key] = inp;
    wrap.append(lbl, inp);
    editor.appendChild(wrap);
  }

  const existingErrs = propUi.editErrors.get(sid) || [];
  syncErr(existingErrs);
  editor.appendChild(errBox);

  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.className = "btn btn-secondary btn-sm";
  resetBtn.textContent = "恢复 AI 建议";
  resetBtn.addEventListener("click", () => {
    propUi.editedDrafts.delete(sid);
    propUi.editedPatches.delete(sid);
    propUi.editErrors.delete(sid);
    const fresh = resolveStickerAiCardDraftValues(
      item,
      propUi.editedPatches,
      propUi.editedDrafts
    );
    for (const def of fieldDefs) {
      inputs[def.key].value = fresh[def.draftKey] || "";
    }
    syncErr([]);
    onDraftChange();
  });
  editor.appendChild(resetBtn);
  return editor;
}

function _buildCopilotProposalCard(proposal) {
  const pid = String(proposal?.proposal_id || "");
  const ptype = String(proposal?.type || "edit");
  const action = String(proposal?.action || "");
  const status = String(proposal?.status || "pending");
  const isPending = status === "pending";
  const isDanger = ptype === "action" && action === "delete";
  const items = Array.isArray(proposal?.items) ? proposal.items : [];
  const propUi = _getProposalUiState(proposal);

  const card = document.createElement("div");
  card.className = `sticker-copilot-proposal${isDanger ? " is-danger" : ""}${
    !isPending ? " is-resolved" : ""
  }`;
  card.dataset.proposalId = pid;

  const head = document.createElement("div");
  head.className = "sticker-copilot-proposal-head";
  const title = document.createElement("span");
  title.className = "sticker-copilot-proposal-title";
  if (ptype === "edit") {
    title.textContent = proposal.auto_applied
      ? `已自动应用元数据修改 (${items.length} 张)`
      : `元数据修改提案 (${items.length} 张)`;
  } else if (action === "delete") {
    title.textContent = `删除表情包确认 (${items.length} 张)`;
  } else if (action === "pin") {
    title.textContent = proposal.auto_applied
      ? `已自动置顶 (${items.length} 张)`
      : `置顶提案 (${items.length} 张)`;
  } else {
    title.textContent = proposal.auto_applied
      ? `已自动取消置顶 (${items.length} 张)`
      : `取消置顶提案 (${items.length} 张)`;
  }
  const stMeta = formatStickerCopilotProposalStatus(status);
  const badge = document.createElement("span");
  badge.className = `sticker-copilot-proposal-badge ${stMeta.cls}`;
  badge.textContent = stMeta.label;
  head.append(title, badge);
  card.appendChild(head);

  if (isDanger) {
    const warn = document.createElement("div");
    warn.className = "sticker-copilot-danger-warn";
    warn.textContent =
      proposal.warning ||
      "删除表情包不可恢复，且删除后将自动加入自动收图黑名单。";
    card.appendChild(warn);
  }

  const list = document.createElement("div");
  list.className = "sticker-copilot-proposal-items";

  let applyBtnRef = null;
  const updateApplyBtnState = () => {
    if (!applyBtnRef || !isPending) return;
    let validCount = 0;
    let hasInlineErr = false;
    for (const it of items) {
      const sid = Number(it.id);
      if (!propUi.selectedIds.has(sid)) continue;
      if (propUi.editErrors.has(sid)) hasInlineErr = true;
      validCount += 1;
    }
    applyBtnRef.disabled =
      propUi.busy ||
      stickerCopilotState.readOnly ||
      validCount === 0 ||
      hasInlineErr;
    if (propUi.busy) {
      applyBtnRef.textContent = "处理中...";
    } else if (action === "delete") {
      applyBtnRef.textContent = `确认删除 (${validCount} 张)`;
    } else if (action === "pin") {
      applyBtnRef.textContent = `确认置顶 (${validCount} 张)`;
    } else if (action === "unpin") {
      applyBtnRef.textContent = `确认取消置顶 (${validCount} 张)`;
    } else {
      applyBtnRef.textContent = `一键应用 (${validCount} 项)`;
    }
  };

  for (const item of items) {
    const sid = Number(item.id);
    const sticker = _findStickerById(sid);
    const row = document.createElement("div");
    row.className = "sticker-copilot-proposal-item";

    const rowTop = document.createElement("div");
    rowTop.className = "sticker-copilot-proposal-item-top";

    if (isPending) {
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.className = "sticker-copilot-proposal-check";
      cb.checked = propUi.selectedIds.has(sid);
      cb.disabled = propUi.busy || stickerCopilotState.readOnly;
      cb.addEventListener("change", () => {
        if (cb.checked) propUi.selectedIds.add(sid);
        else propUi.selectedIds.delete(sid);
        updateApplyBtnState();
      });
      rowTop.appendChild(cb);
    }

    const thumb = document.createElement("img");
    thumb.className = "sticker-copilot-proposal-thumb";
    thumb.alt = `#${sid}`;
    bindStickerImageSrc(thumb, sid, {
      preview: true,
      imageV: sticker?.image_v || "",
    });
    rowTop.appendChild(thumb);

    const meta = document.createElement("div");
    meta.className = "sticker-copilot-proposal-item-meta";
    const idBtn = document.createElement("button");
    idBtn.type = "button";
    idBtn.className = "sticker-ref-link mono";
    idBtn.textContent = `#${sid}`;
    idBtn.addEventListener("click", () => focusStickerCardById(sid));
    meta.appendChild(idBtn);

    if (item.reason) {
      const reasonEl = document.createElement("span");
      reasonEl.className = "sticker-copilot-proposal-reason";
      reasonEl.textContent = item.reason;
      meta.appendChild(reasonEl);
    } else if (ptype === "action" && item.description) {
      const descEl = document.createElement("span");
      descEl.className = "sticker-copilot-proposal-reason";
      descEl.textContent = item.description;
      meta.appendChild(descEl);
    }
    rowTop.appendChild(meta);

    let diffWrap = null;
    if (ptype === "edit" && isPending) {
      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn btn-secondary btn-sm";
      editBtn.textContent = propUi.editingIds.has(sid) ? "收起" : "微调";
      editBtn.disabled = propUi.busy || stickerCopilotState.readOnly;
      editBtn.addEventListener("click", () => {
        if (propUi.editingIds.has(sid)) propUi.editingIds.delete(sid);
        else propUi.editingIds.add(sid);
        renderStickerCopilotMessages();
      });
      rowTop.appendChild(editBtn);
    }

    row.appendChild(rowTop);

    if (ptype === "edit") {
      const effPatch = getEffectiveStickerAiPatch(item, propUi.editedPatches);
      diffWrap = document.createElement("div");
      diffWrap.appendChild(_buildCopilotDiffList(item.before || {}, effPatch));
      row.appendChild(diffWrap);

      if (isPending) {
        const inlineEd = _buildCopilotInlineEditor(proposal, item, propUi, () => {
          const nextPatch = getEffectiveStickerAiPatch(item, propUi.editedPatches);
          diffWrap.textContent = "";
          diffWrap.appendChild(_buildCopilotDiffList(item.before || {}, nextPatch));
          updateApplyBtnState();
        });
        row.appendChild(inlineEd);
      }
    }

    list.appendChild(row);
  }
  card.appendChild(list);

  if (proposal.result && typeof proposal.result === "object") {
    const res = proposal.result;
    const parts = [];
    if (Array.isArray(res.applied) && res.applied.length > 0) {
      parts.push(`成功 ${res.applied.length} 项`);
    }
    if (Array.isArray(res.deleted_ids) && res.deleted_ids.length > 0) {
      parts.push(`已删除 ${res.deleted_ids.length} 张`);
    }
    if (Array.isArray(res.conflicts) && res.conflicts.length > 0) {
      parts.push(
        `版本冲突 ${res.conflicts.length} 项 (#${res.conflicts.join(", #")})`
      );
    }
    if (Array.isArray(res.failed) && res.failed.length > 0) {
      parts.push(`失败 ${res.failed.length} 项`);
    }
    if (parts.length > 0) {
      const resEl = document.createElement("div");
      resEl.className = "sticker-copilot-proposal-result";
      resEl.textContent = parts.join(" · ");
      card.appendChild(resEl);
    }
  }

  if (propUi.error) {
    const errEl = document.createElement("div");
    errEl.className = "inline-error";
    errEl.textContent = propUi.error;
    card.appendChild(errEl);
  }

  if (isPending) {
    const foot = document.createElement("div");
    foot.className = "sticker-copilot-proposal-actions";
    const dismissBtn = document.createElement("button");
    dismissBtn.type = "button";
    dismissBtn.className = "btn btn-secondary btn-sm";
    dismissBtn.textContent = "忽略";
    dismissBtn.disabled = propUi.busy || stickerCopilotState.readOnly;
    dismissBtn.addEventListener("click", () => {
      void handleDismissCopilotProposal(pid);
    });

    const applyBtn = document.createElement("button");
    applyBtn.type = "button";
    applyBtn.className = isDanger ? "btn btn-danger btn-sm" : "btn btn-primary btn-sm";
    applyBtnRef = applyBtn;
    applyBtn.addEventListener("click", () => {
      void handleApplyCopilotProposal(proposal);
    });
    updateApplyBtnState();
    foot.append(dismissBtn, applyBtn);
    card.appendChild(foot);
  }

  return card;
}

export function computeCopilotMessageRefSlice(
  referencedIds,
  expanded = false,
  limit = STICKER_COPILOT_REF_STRIP_COLLAPSE_LIMIT
) {
  const refs = Array.isArray(referencedIds) ? referencedIds : [];
  const maxVisible = Math.max(
    1,
    Number(limit) || STICKER_COPILOT_REF_STRIP_COLLAPSE_LIMIT
  );
  if (refs.length <= maxVisible) {
    return {
      visibleIds: refs.slice(),
      hiddenCount: 0,
      collapsible: false,
      expanded: false,
    };
  }
  if (expanded) {
    return {
      visibleIds: refs.slice(),
      hiddenCount: 0,
      collapsible: true,
      expanded: true,
    };
  }
  return {
    visibleIds: refs.slice(0, maxVisible),
    hiddenCount: refs.length - maxVisible,
    collapsible: true,
    expanded: false,
  };
}

export function snapshotCopilotScrollPositions(messagesEl) {
  const proposalScrollTops = new Map();
  if (!messagesEl) {
    return { containerScrollTop: 0, proposalScrollTops };
  }
  if (typeof messagesEl.querySelectorAll === "function") {
    const itemsEls = messagesEl.querySelectorAll(
      ".sticker-copilot-proposal[data-proposal-id] .sticker-copilot-proposal-items"
    );
    for (const el of itemsEls) {
      const card =
        typeof el.closest === "function"
          ? el.closest(".sticker-copilot-proposal[data-proposal-id]")
          : null;
      const pid = card?.dataset?.proposalId;
      if (pid) {
        proposalScrollTops.set(String(pid), el.scrollTop || 0);
      }
    }
  }
  return {
    containerScrollTop: messagesEl.scrollTop || 0,
    proposalScrollTops,
  };
}

export function restoreCopilotScrollPositions(messagesEl, snapshot) {
  if (!messagesEl || !snapshot) return;
  if (
    snapshot.proposalScrollTops instanceof Map &&
    snapshot.proposalScrollTops.size > 0 &&
    typeof messagesEl.querySelectorAll === "function"
  ) {
    const itemsEls = messagesEl.querySelectorAll(
      ".sticker-copilot-proposal[data-proposal-id] .sticker-copilot-proposal-items"
    );
    for (const el of itemsEls) {
      const card =
        typeof el.closest === "function"
          ? el.closest(".sticker-copilot-proposal[data-proposal-id]")
          : null;
      const pid = card?.dataset?.proposalId;
      if (pid && snapshot.proposalScrollTops.has(String(pid))) {
        el.scrollTop = snapshot.proposalScrollTops.get(String(pid));
      }
    }
  }
  messagesEl.scrollTop = snapshot.containerScrollTop || 0;
}

export function buildStickerCopilotErrorMessage({
  sessionId = "",
  content = "",
  retryContent = "",
  retryRefs = [],
  toolSteps = [],
  id = -Date.now() - 1,
} = {}) {
  return {
    id,
    session_id: String(sessionId || ""),
    role: "assistant",
    content: String(content || "表情包助手执行失败。"),
    is_error: true,
    retry_content: String(retryContent || ""),
    retry_refs: Array.isArray(retryRefs) ? retryRefs.slice() : [],
    tool_steps: Array.isArray(toolSteps) ? toolSteps.slice() : [],
    proposals: [],
  };
}

function _sameRefIdList(a, b) {
  const arrA = Array.isArray(a) ? a : [];
  const arrB = Array.isArray(b) ? b : [];
  if (arrA.length !== arrB.length) return false;
  for (let i = 0; i < arrA.length; i += 1) {
    if (Number(arrA[i]) !== Number(arrB[i])) return false;
  }
  return true;
}

function _mergeCopilotEffectiveRefIds(referencedIds, content) {
  const out = [];
  const seen = new Set();
  const pushId = (raw) => {
    const num = Number(raw);
    if (Number.isSafeInteger(num) && num > 0 && !seen.has(num)) {
      seen.add(num);
      out.push(num);
    }
  };
  if (Array.isArray(referencedIds)) {
    for (const rid of referencedIds) {
      pushId(rid);
      if (out.length >= STICKER_COPILOT_MAX_REFS) return out;
    }
  }
  for (const tok of splitStickerMentionTokens(content)) {
    if (tok.type === "sticker_ref") {
      pushId(tok.id);
      if (out.length >= STICKER_COPILOT_MAX_REFS) return out;
    }
  }
  return out;
}

export function reconcileCopilotMessagesOnServerMessage(
  messages,
  { optimisticUser = null, userMessage = null, assistantMessage = null } = {}
) {
  const next = Array.isArray(messages) ? messages.slice() : [];
  let uIdx = optimisticUser ? next.indexOf(optimisticUser) : -1;

  if (userMessage) {
    const targetContent = String(userMessage.content || "").trim();
    const targetEffectiveRefs = _mergeCopilotEffectiveRefIds(
      userMessage.referenced_ids,
      targetContent
    );
    const optRawRefs = optimisticUser ? optimisticUser.referenced_ids : null;

    const matchesRetriedTurn = (candContent, candRefs) => {
      if (String(candContent || "").trim() !== targetContent) return false;
      if (
        _sameRefIdList(
          _mergeCopilotEffectiveRefIds(candRefs, candContent),
          targetEffectiveRefs
        )
      ) {
        return true;
      }
      if (optRawRefs !== null && _sameRefIdList(candRefs, optRawRefs)) {
        return true;
      }
      return false;
    };

    if (uIdx !== -1) {
      next[uIdx] = userMessage;
    } else {
      uIdx = next.length;
      next.push(userMessage);
    }

    // Remove transient client error bubble(s) belonging to this retried turn
    // (and their orphaned negative-id optimistic user message if identical).
    while (uIdx > 0) {
      const prev = next[uIdx - 1];
      if (prev && Number(prev.id) < 0 && prev.is_error) {
        const retryContent = String(prev.retry_content || "").trim();
        const isMatchingErr =
          !retryContent || matchesRetriedTurn(retryContent, prev.retry_refs);
        if (!isMatchingErr) break;
        next.splice(uIdx - 1, 1);
        uIdx -= 1;
        if (uIdx > 0) {
          const beforeErr = next[uIdx - 1];
          if (
            beforeErr &&
            Number(beforeErr.id) < 0 &&
            beforeErr.role === "user" &&
            matchesRetriedTurn(beforeErr.content, beforeErr.referenced_ids)
          ) {
            next.splice(uIdx - 1, 1);
            uIdx -= 1;
          }
        }
        continue;
      }
      break;
    }

    // Deduplicate any other message sharing the same server user_message.id
    // (happens when backend reuses an unanswered trailing user row on retry).
    const serverUid = userMessage.id;
    if (serverUid != null) {
      for (let i = next.length - 1; i >= 0; i -= 1) {
        if (i !== uIdx && next[i] && next[i].id === serverUid) {
          next.splice(i, 1);
          if (i < uIdx) uIdx -= 1;
        }
      }
    }
  }

  if (assistantMessage) {
    next.push(assistantMessage);
  }
  return next;
}

function _buildCopilotMessageEl(msg) {
  const role = msg.role === "user" ? "user" : "assistant";
  const wrap = document.createElement("div");
  wrap.className = `sticker-copilot-msg is-${role}`;

  if (role === "user" && Array.isArray(msg.referenced_ids) && msg.referenced_ids.length > 0) {
    const refsRow = document.createElement("div");
    refsRow.className = "sticker-copilot-msg-refs";
    const msgRefKey = msg.id != null ? String(msg.id) : "";
    const isExpanded =
      Boolean(msgRefKey) && stickerCopilotState.expandedMsgRefIds.has(msgRefKey);
    const refSlice = computeCopilotMessageRefSlice(msg.referenced_ids, isExpanded);

    for (const sid of refSlice.visibleIds) {
      const sticker = _findStickerById(sid);
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = "sticker-copilot-msg-ref-pill";
      const thumb = document.createElement("img");
      thumb.className = "sticker-copilot-ref-thumb";
      thumb.alt = `#${sid}`;
      bindStickerImageSrc(thumb, sid, {
        preview: true,
        imageV: sticker?.image_v || "",
      });
      const lbl = document.createElement("span");
      lbl.className = "mono";
      lbl.textContent = `#${sid}`;
      pill.append(thumb, lbl);
      pill.addEventListener("click", () => focusStickerCardById(sid));
      refsRow.appendChild(pill);
    }

    if (refSlice.collapsible && msgRefKey) {
      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className =
        "sticker-copilot-msg-ref-pill sticker-copilot-msg-ref-toggle";
      toggleBtn.textContent = refSlice.expanded ? "收起" : `+${refSlice.hiddenCount} 张`;
      toggleBtn.title = refSlice.expanded
        ? "收起多余引用"
        : `展开全部 ${msg.referenced_ids.length} 张引用`;
      toggleBtn.addEventListener("click", () => {
        if (stickerCopilotState.expandedMsgRefIds.has(msgRefKey)) {
          stickerCopilotState.expandedMsgRefIds.delete(msgRefKey);
        } else {
          stickerCopilotState.expandedMsgRefIds.add(msgRefKey);
        }
        renderStickerCopilotMessages({ scrollToBottom: false });
      });
      refsRow.appendChild(toggleBtn);
    }

    wrap.appendChild(refsRow);
  }

  if (role === "assistant" && Array.isArray(msg.tool_steps) && msg.tool_steps.length > 0) {
    const stepsEl = _buildCopilotStepsEl(msg.tool_steps, { open: false });
    if (stepsEl) wrap.appendChild(stepsEl);
  }

  const bubble = document.createElement("div");
  bubble.className = `sticker-copilot-bubble${msg.is_error ? " is-error" : ""}`;
  if (role === "assistant") {
    renderCopilotMarkdownContent(msg.content || "", bubble, {
      onRefClick: focusStickerCardById,
    });
  } else {
    bubble.textContent = msg.content || "";
  }
  if (msg.is_error && typeof msg.retry_content === "string" && msg.retry_content) {
    const retryWrap = document.createElement("div");
    retryWrap.style.marginTop = "6px";
    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "btn btn-secondary btn-sm";
    retryBtn.textContent = "重试";
    retryBtn.addEventListener("click", () => {
      const ui = _getCopilotEls();
      if (ui.input) ui.input.value = msg.retry_content;
      if (Array.isArray(msg.retry_refs) && msg.retry_refs.length > 0) {
        for (const rid of msg.retry_refs) {
          if (
            !stickerCopilotState.referencedIds.includes(rid) &&
            stickerCopilotState.referencedIds.length < STICKER_COPILOT_MAX_REFS
          ) {
            stickerCopilotState.referencedIds.push(rid);
          }
        }
        renderStickerCopilotRefsBar();
      }
      ui.input?.focus();
    });
    retryWrap.appendChild(retryBtn);
    bubble.appendChild(retryWrap);
  }
  wrap.appendChild(bubble);

  if (role === "assistant" && Array.isArray(msg.proposals) && msg.proposals.length > 0) {
    const propsWrap = document.createElement("div");
    propsWrap.className = "sticker-copilot-proposals";
    for (const prop of msg.proposals) {
      propsWrap.appendChild(_buildCopilotProposalCard(prop));
    }
    wrap.appendChild(propsWrap);
  }

  return wrap;
}

function renderStickerCopilotMessages({ scrollToBottom = false } = {}) {
  const ui = _getCopilotEls();
  if (!ui.messages) return;
  const scrollSnap = scrollToBottom
    ? null
    : snapshotCopilotScrollPositions(ui.messages);
  ui.messages.textContent = "";
  if (stickerCopilotState.messages.length === 0 && !stickerCopilotState.streaming) {
    const empty = document.createElement("div");
    empty.className = "sticker-copilot-empty";
    empty.textContent =
      "可以直接让我盘点图库、检索、看图核实、批量纠错、置顶或清理表情包；点击左侧卡片「引用」或输入 # 可精准指定表情包。";
    ui.messages.appendChild(empty);
    return;
  }
  const frag = document.createDocumentFragment();
  for (const msg of stickerCopilotState.messages) {
    frag.appendChild(_buildCopilotMessageEl(msg));
  }
  ui.messages.appendChild(frag);
  if (stickerCopilotState.liveAssistantEl) {
    ui.messages.appendChild(stickerCopilotState.liveAssistantEl);
  }
  if (scrollToBottom) {
    ui.messages.scrollTop = ui.messages.scrollHeight;
  } else if (scrollSnap) {
    restoreCopilotScrollPositions(ui.messages, scrollSnap);
  }
}

function _replaceProposalInMessages(updatedProp) {
  if (!updatedProp || !updatedProp.proposal_id) return;
  const pid = String(updatedProp.proposal_id);
  for (const msg of stickerCopilotState.messages) {
    if (!Array.isArray(msg.proposals)) continue;
    const idx = msg.proposals.findIndex((p) => String(p?.proposal_id || "") === pid);
    if (idx !== -1) {
      msg.proposals[idx] = updatedProp;
      break;
    }
  }
}

async function handleApplyCopilotProposal(proposal) {
  const sid = stickerCopilotState.activeSessionId;
  const pid = String(proposal?.proposal_id || "");
  if (!sid || !pid) return;
  const propUi = _getProposalUiState(proposal);
  if (propUi.busy) return;

  const selectedIds = Array.from(propUi.selectedIds);
  if (selectedIds.length === 0) {
    propUi.error = "请至少勾选 1 项再应用。";
    renderStickerCopilotMessages();
    return;
  }

  const patchOverrides = {};
  if (proposal.type === "edit") {
    for (const item of proposal.items || []) {
      const itemId = Number(item.id);
      if (!propUi.selectedIds.has(itemId)) continue;
      if (propUi.editErrors.has(itemId)) {
        propUi.error = `表情包 #${itemId} 存在字段校验错误，请修正后再应用。`;
        renderStickerCopilotMessages();
        return;
      }
      if (propUi.editedPatches.has(itemId)) {
        patchOverrides[String(itemId)] = propUi.editedPatches.get(itemId);
      }
    }
  }

  propUi.busy = true;
  propUi.error = "";
  renderStickerCopilotMessages();

  try {
    const res = await apiFetch(
      `/api/sticker-agent/sessions/${encodeURIComponent(sid)}/proposals/${encodeURIComponent(pid)}/apply`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          selected_ids: selectedIds,
          patch_overrides:
            Object.keys(patchOverrides).length > 0 ? patchOverrides : undefined,
        }),
      }
    );
    if (res.status === 401) {
      openAuthModal();
      return;
    }
    const data = res.data || {};
    if (!res.ok) {
      propUi.error = data.detail || "应用提案失败，请稍后重试。";
      showToast(propUi.error, "danger");
      return;
    }
    if (data.proposal) {
      _replaceProposalInMessages(data.proposal);
    }
    syncStickersFromCopilotPayload(data);
    if (Array.isArray(data.conflicts) && data.conflicts.length > 0) {
      propUi.error = `部分条目发生版本冲突（#${data.conflicts.join(", #")}），已同步最新数据，请核对后重试。`;
      showToast(propUi.error, "warning", 5000);
    } else if (Array.isArray(data.deleted_ids) && data.deleted_ids.length > 0) {
      showToast(
        `已删除 ${data.deleted_ids.length} 张表情包并加入自动收图黑名单。`,
        "success"
      );
    } else {
      const okCnt = (data.applied || []).length;
      showToast(`已成功应用 ${okCnt} 项变更。`, "success");
    }
  } catch (err) {
    propUi.error = `网络错误：${err instanceof Error ? err.message : String(err)}`;
    showToast(propUi.error, "danger");
  } finally {
    propUi.busy = false;
    renderStickerCopilotMessages();
  }
}

async function handleDismissCopilotProposal(proposalId) {
  const sid = stickerCopilotState.activeSessionId;
  if (!sid || !proposalId) return;
  try {
    const res = await apiFetch(
      `/api/sticker-agent/sessions/${encodeURIComponent(sid)}/proposals/${encodeURIComponent(proposalId)}/dismiss`,
      { method: "POST" }
    );
    if (res.status === 401) {
      openAuthModal();
      return;
    }
    if (!res.ok) {
      showToast(res.data?.detail || "忽略提案失败。", "danger");
      return;
    }
    if (res.data?.proposal) {
      _replaceProposalInMessages(res.data.proposal);
    }
    renderStickerCopilotMessages();
  } catch (err) {
    showToast(`操作失败：${err instanceof Error ? err.message : String(err)}`, "danger");
  }
}

async function ensureStickerCopilotLoaded({ force = false } = {}) {
  if (stickerCopilotState.loading) return;
  if (stickerCopilotState.loaded && !force) return;
  stickerCopilotState.loading = true;
  try {
    if (!modelPresetsState.loaded) {
      void loadModelPresets({ silent: true });
    }
    const res = await apiFetch("/api/sticker-agent/sessions");
    if (res.status === 401) return;
    if (!res.ok || !res.data) return;
    stickerCopilotState.sessions = Array.isArray(res.data.sessions)
      ? res.data.sessions
      : [];
    stickerCopilotState.readOnly = Boolean(res.data.read_only);
    stickerCopilotState.loaded = true;

    if (stickerCopilotState.sessions.length > 0) {
      const keepExisting = stickerCopilotState.sessions.some(
        (s) => s.session_id === stickerCopilotState.activeSessionId
      );
      const targetId = keepExisting
        ? stickerCopilotState.activeSessionId
        : stickerCopilotState.sessions[0].session_id;
      await selectStickerCopilotSession(targetId);
    } else {
      stickerCopilotState.activeSessionId = "";
      stickerCopilotState.activeSession = null;
      stickerCopilotState.messages = [];
      stickerCopilotState.expandedMsgRefIds.clear();
      syncStickerCopilotControlsDom();
      renderStickerCopilotMessages();
    }
  } finally {
    stickerCopilotState.loading = false;
  }
}

async function selectStickerCopilotSession(sessionId) {
  const sid = String(sessionId || "").trim();
  if (!sid) {
    stickerCopilotState.activeSessionId = "";
    stickerCopilotState.activeSession = null;
    stickerCopilotState.messages = [];
    stickerCopilotState.expandedMsgRefIds.clear();
    syncStickerCopilotControlsDom();
    renderStickerCopilotMessages();
    return;
  }
  const res = await apiFetch(
    `/api/sticker-agent/sessions/${encodeURIComponent(sid)}`
  );
  if (res.status === 401) {
    openAuthModal();
    return;
  }
  if (!res.ok || !res.data) {
    showToast(res.data?.detail || "加载会话详情失败。", "danger");
    return;
  }
  stickerCopilotState.activeSessionId = sid;
  stickerCopilotState.activeSession = res.data.session || null;
  stickerCopilotState.messages = Array.isArray(res.data.messages)
    ? res.data.messages
    : [];
  stickerCopilotState.readOnly = Boolean(res.data.read_only);
  stickerCopilotState.proposalUi.clear();
  stickerCopilotState.expandedMsgRefIds.clear();
  syncStickerCopilotControlsDom();
  renderStickerCopilotMessages({ scrollToBottom: true });
}

async function createStickerCopilotSession({
  modelPresetId = "",
  autoApply = false,
} = {}) {
  const res = await apiFetch("/api/sticker-agent/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_preset_id: modelPresetId,
      auto_apply: Boolean(autoApply),
    }),
  });
  if (res.status === 401) {
    openAuthModal();
    return null;
  }
  if (!res.ok || !res.data?.session) {
    showToast(res.data?.detail || "新建对话失败。", "danger");
    return null;
  }
  const sess = res.data.session;
  stickerCopilotState.sessions = [
    sess,
    ...stickerCopilotState.sessions.filter(
      (s) => s.session_id !== sess.session_id
    ),
  ];
  stickerCopilotState.activeSessionId = sess.session_id;
  stickerCopilotState.activeSession = sess;
  stickerCopilotState.messages = [];
  stickerCopilotState.proposalUi.clear();
  stickerCopilotState.expandedMsgRefIds.clear();
  syncStickerCopilotControlsDom();
  renderStickerCopilotMessages();
  return sess;
}

async function patchActiveStickerCopilotSession(patch) {
  const sid = stickerCopilotState.activeSessionId;
  if (!sid) {
    if (Object.prototype.hasOwnProperty.call(patch, "model_preset_id")) {
      stickerCopilotState.draftModelPresetId = patch.model_preset_id;
    }
    if (Object.prototype.hasOwnProperty.call(patch, "auto_apply")) {
      stickerCopilotState.draftAutoApply = Boolean(patch.auto_apply);
    }
    return;
  }
  const res = await apiFetch(
    `/api/sticker-agent/sessions/${encodeURIComponent(sid)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }
  );
  if (res.status === 401) {
    openAuthModal();
    return;
  }
  if (!res.ok || !res.data?.session) {
    showToast(res.data?.detail || "更新会话设置失败。", "danger");
    syncStickerCopilotControlsDom();
    return;
  }
  const updated = res.data.session;
  stickerCopilotState.activeSession = updated;
  stickerCopilotState.sessions = stickerCopilotState.sessions.map((s) =>
    s.session_id === updated.session_id ? updated : s
  );
  syncStickerCopilotControlsDom();
}

async function deleteActiveStickerCopilotSession() {
  const sid = stickerCopilotState.activeSessionId;
  if (!sid || stickerCopilotState.streaming) return;
  const res = await apiFetch(
    `/api/sticker-agent/sessions/${encodeURIComponent(sid)}`,
    { method: "DELETE" }
  );
  if (res.status === 401) {
    openAuthModal();
    return;
  }
  if (!res.ok) {
    showToast(res.data?.detail || "删除会话失败。", "danger");
    return;
  }
  stickerCopilotState.sessions = stickerCopilotState.sessions.filter(
    (s) => s.session_id !== sid
  );
  if (stickerCopilotState.sessions.length > 0) {
    await selectStickerCopilotSession(stickerCopilotState.sessions[0].session_id);
  } else {
    stickerCopilotState.activeSessionId = "";
    stickerCopilotState.activeSession = null;
    stickerCopilotState.messages = [];
    stickerCopilotState.expandedMsgRefIds.clear();
    syncStickerCopilotControlsDom();
    renderStickerCopilotMessages();
  }
  showToast("已删除该助手会话。", "info", 2000);
}

function _renderLiveAssistantPlaceholder() {
  const wrap = stickerCopilotState.liveAssistantEl;
  if (!wrap) return;
  wrap.textContent = "";
  if (stickerCopilotState.liveSteps.length > 0) {
    const stepsEl = _buildCopilotStepsEl(stickerCopilotState.liveSteps, {
      open: true,
    });
    if (stepsEl) wrap.appendChild(stepsEl);
  }
  const bubble = document.createElement("div");
  bubble.className = "sticker-copilot-bubble is-thinking";
  bubble.textContent =
    stickerCopilotState.liveSteps.length > 0
      ? "正在整合工具结果..."
      : "正在思考并规划工具调用...";
  wrap.appendChild(bubble);
  const ui = _getCopilotEls();
  if (ui.messages) ui.messages.scrollTop = ui.messages.scrollHeight;
}

async function sendStickerCopilotMessage() {
  if (stickerCopilotState.streaming || stickerCopilotState.readOnly) return;
  const ui = _getCopilotEls();
  const content = String(ui.input?.value || "").trim();
  if (!content) return;

  closeStickerMentionPopup();

  let sid = stickerCopilotState.activeSessionId;
  if (!sid) {
    const created = await createStickerCopilotSession({
      modelPresetId: stickerCopilotState.draftModelPresetId,
      autoApply: stickerCopilotState.draftAutoApply,
    });
    if (!created) return;
    sid = created.session_id;
  }

  const refIds = stickerCopilotState.referencedIds.slice();
  if (ui.input) ui.input.value = "";
  stickerCopilotState.referencedIds = [];
  renderStickerCopilotRefsBar();

  const prevMaxServerMsgId = stickerCopilotState.messages.reduce((maxId, m) => {
    const mid = Number(m?.id);
    return Number.isSafeInteger(mid) && mid > maxId ? mid : maxId;
  }, 0);

  const optimisticUser = {
    id: -Date.now(),
    session_id: sid,
    role: "user",
    content,
    referenced_ids: refIds,
    tool_steps: [],
    proposals: [],
  };
  stickerCopilotState.messages.push(optimisticUser);

  const liveEl = document.createElement("div");
  liveEl.className = "sticker-copilot-msg is-assistant";
  stickerCopilotState.liveAssistantEl = liveEl;
  stickerCopilotState.liveSteps = [];
  stickerCopilotState.streaming = true;
  const controller =
    typeof AbortController !== "undefined" ? new AbortController() : null;
  stickerCopilotState.abortController = controller;
  syncStickerCopilotControlsDom();
  if (ui.status) ui.status.textContent = "助手运行中...";
  renderStickerCopilotMessages({ scrollToBottom: true });
  _renderLiveAssistantPlaceholder();

  const rollbackOptimistic = () => {
    const idx = stickerCopilotState.messages.indexOf(optimisticUser);
    if (idx !== -1) {
      stickerCopilotState.messages.splice(idx, 1);
    }
    if (ui.input && !ui.input.value) ui.input.value = content;
    if (refIds.length > 0) {
      for (const rid of refIds) {
        if (!stickerCopilotState.referencedIds.includes(rid)) {
          stickerCopilotState.referencedIds.push(rid);
        }
      }
      renderStickerCopilotRefsBar();
    }
  };

  const streamFlags = {
    receivedDone: false,
    receivedMessage: false,
    receivedError: false,
    aborted: false,
  };
  let needsSessionRefresh = false;

  try {
    const headers = { "Content-Type": "application/json" };
    const token = getAuthToken();
    if (token) headers.Authorization = `Bearer ${token}`;

    const resp = await fetch(
      `/api/sticker-agent/sessions/${encodeURIComponent(sid)}/chat`,
      {
        method: "POST",
        headers,
        body: JSON.stringify({ content, referenced_ids: refIds }),
        signal: controller?.signal,
      }
    );

    if (resp.status === 401) {
      rollbackOptimistic();
      openAuthModal();
      return;
    }
    if (!resp.ok) {
      let errMsg = `请求失败 (HTTP ${resp.status})`;
      try {
        const errData = await resp.json();
        if (errData?.detail) errMsg = errData.detail;
      } catch {
        // ignore
      }
      rollbackOptimistic();
      showToast(errMsg, "danger");
      return;
    }

    const dispatchEvent = (ev) => {
      if (ev.event === "done") streamFlags.receivedDone = true;
      if (ev.event === "message") streamFlags.receivedMessage = true;
      if (ev.event === "error") streamFlags.receivedError = true;
      _handleCopilotSseEvent(ev.event, ev.data, {
        optimisticUser,
        sessionId: sid,
        content,
        refIds,
      });
    };

    if (!resp.body || typeof resp.body.getReader !== "function") {
      const fullText = await resp.text();
      const { events } = parseSseChunkBuffer(`${fullText}\n\n`);
      for (const ev of events) {
        dispatchEvent(ev);
      }
    } else {
      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          buf += decoder.decode();
          break;
        }
        buf += decoder.decode(value, { stream: true });
        const { events, remainder } = parseSseChunkBuffer(buf);
        buf = remainder;
        for (const ev of events) {
          dispatchEvent(ev);
        }
      }
      if (buf.trim()) {
        const { events } = parseSseChunkBuffer(`${buf}\n\n`);
        for (const ev of events) {
          dispatchEvent(ev);
        }
      }
    }

    const completion = evaluateStickerCopilotStreamCompletion(streamFlags);
    if (completion.unexpectedEof) {
      stickerCopilotState.messages.push(
        buildStickerCopilotErrorMessage({
          sessionId: sid,
          content: completion.message,
          retryContent: content,
          retryRefs: refIds,
          toolSteps: stickerCopilotState.liveSteps.slice(),
        })
      );
      showToast(completion.message, "danger", 5000);
      needsSessionRefresh = true;
    }
  } catch (err) {
    if (err?.name === "AbortError") {
      streamFlags.aborted = true;
      showToast("已停止当前助手生成。", "info", 2000);
    } else {
      const errDetail = `助手连接中断：${
        err instanceof Error ? err.message : String(err)
      }。请点击「重试」或刷新会话。`;
      stickerCopilotState.messages.push(
        buildStickerCopilotErrorMessage({
          sessionId: sid,
          content: errDetail,
          retryContent: content,
          retryRefs: refIds,
          toolSteps: stickerCopilotState.liveSteps.slice(),
        })
      );
      showToast(errDetail, "danger", 5000);
      needsSessionRefresh = true;
    }
  } finally {
    stickerCopilotState.streaming = false;
    stickerCopilotState.abortController = null;
    stickerCopilotState.liveAssistantEl = null;
    stickerCopilotState.liveSteps = [];
    if (ui.status) ui.status.textContent = "";
    syncStickerCopilotControlsDom();
    renderStickerCopilotMessages({ scrollToBottom: true });
    if (needsSessionRefresh && sid) {
      void (async () => {
        try {
          const refreshRes = await apiFetch(
            `/api/sticker-agent/sessions/${encodeURIComponent(sid)}`
          );
          if (
            refreshRes.ok &&
            refreshRes.data &&
            stickerCopilotState.activeSessionId === sid
          ) {
            const serverMsgs = Array.isArray(refreshRes.data.messages)
              ? refreshRes.data.messages
              : [];
            if (
              shouldReplaceMessagesAfterCopilotEofRefresh(
                serverMsgs,
                prevMaxServerMsgId
              )
            ) {
              stickerCopilotState.activeSession =
                refreshRes.data.session || stickerCopilotState.activeSession;
              stickerCopilotState.messages = serverMsgs;
              syncStickerCopilotControlsDom();
              renderStickerCopilotMessages({ scrollToBottom: true });
            }
          }
        } catch {
          // keep local error bubble visible
        }
      })();
    }
  }
}

function _handleCopilotSseEvent(eventName, data, ctx = {}) {
  if (!data || typeof data !== "object") return;
  const { optimisticUser = null, sessionId = "", content = "", refIds = [] } = ctx;
  if (eventName === "step") {
    const idx = stickerCopilotState.liveSteps.findIndex(
      (s) => s.step_id && s.step_id === data.step_id
    );
    if (idx !== -1) {
      stickerCopilotState.liveSteps[idx] = {
        ...stickerCopilotState.liveSteps[idx],
        ...data,
      };
    } else {
      stickerCopilotState.liveSteps.push(data);
    }
    _renderLiveAssistantPlaceholder();
    return;
  }
  if (eventName === "applied_stickers") {
    syncStickersFromCopilotPayload(data);
    return;
  }
  if (eventName === "message") {
    stickerCopilotState.messages = reconcileCopilotMessagesOnServerMessage(
      stickerCopilotState.messages,
      {
        optimisticUser,
        userMessage: data.user_message || null,
        assistantMessage: data.message || null,
      }
    );
    if (data.session) {
      stickerCopilotState.activeSession = data.session;
      const others = stickerCopilotState.sessions.filter(
        (s) => s.session_id !== data.session.session_id
      );
      stickerCopilotState.sessions = [data.session, ...others];
      syncStickerCopilotControlsDom();
    }
    stickerCopilotState.liveAssistantEl = null;
    renderStickerCopilotMessages({ scrollToBottom: true });
    return;
  }
  if (eventName === "error") {
    const errDetail =
      (typeof data.detail === "string" && data.detail.trim()) ||
      "表情包助手执行失败。";
    stickerCopilotState.messages.push(
      buildStickerCopilotErrorMessage({
        sessionId,
        content: errDetail,
        retryContent: content,
        retryRefs: refIds,
        toolSteps: stickerCopilotState.liveSteps.slice(),
      })
    );
    stickerCopilotState.liveAssistantEl = null;
    showToast(errDetail, "danger", 5000);
    renderStickerCopilotMessages({ scrollToBottom: true });
  }
}

function closeStickerMentionPopup() {
  stickerCopilotState.mentionOpen = false;
  stickerCopilotState.mentionStart = -1;
  stickerCopilotState.mentionCandidates = [];
  stickerCopilotState.mentionActiveIdx = 0;
  const ui = _getCopilotEls();
  if (ui.mentionPopup) {
    ui.mentionPopup.classList.add("hidden");
    ui.mentionPopup.textContent = "";
  }
}

function _renderStickerMentionPopup() {
  const ui = _getCopilotEls();
  if (!ui.mentionPopup) return;
  const items = stickerCopilotState.mentionCandidates;
  if (!stickerCopilotState.mentionOpen || items.length === 0) {
    ui.mentionPopup.classList.add("hidden");
    ui.mentionPopup.textContent = "";
    return;
  }
  ui.mentionPopup.textContent = "";
  items.forEach((sticker, idx) => {
    const opt = document.createElement("button");
    opt.type = "button";
    opt.role = "option";
    opt.className = `sticker-copilot-mention-item${
      idx === stickerCopilotState.mentionActiveIdx ? " is-active" : ""
    }`;
    const thumb = document.createElement("img");
    thumb.className = "sticker-copilot-ref-thumb";
    thumb.alt = `#${sticker.id}`;
    bindStickerImageSrc(thumb, sticker.id, {
      preview: true,
      imageV: sticker.image_v || "",
    });
    const idEl = document.createElement("span");
    idEl.className = "mono sticker-copilot-mention-id";
    idEl.textContent = `#${sticker.id}`;
    const descEl = document.createElement("span");
    descEl.className = "sticker-copilot-mention-desc";
    descEl.textContent =
      sticker.description || sticker.ocr_text || sticker.category || "（无描述）";
    opt.append(thumb, idEl, descEl);
    opt.addEventListener("mousedown", (ev) => {
      ev.preventDefault();
      _selectStickerMentionCandidate(sticker);
    });
    ui.mentionPopup.appendChild(opt);
  });
  ui.mentionPopup.classList.remove("hidden");
}

function _selectStickerMentionCandidate(sticker) {
  const ui = _getCopilotEls();
  if (!ui.input || !sticker) return;
  const val = ui.input.value || "";
  const cursor = ui.input.selectionStart ?? val.length;
  const start = stickerCopilotState.mentionStart;
  if (start >= 0 && start <= cursor) {
    const before = val.slice(0, start);
    const after = val.slice(cursor);
    const inserted = `#${sticker.id} `;
    ui.input.value = `${before}${inserted}${after}`;
    const nextPos = before.length + inserted.length;
    ui.input.setSelectionRange(nextPos, nextPos);
  }
  quoteStickersToCopilot([sticker.id], { focus: true });
  closeStickerMentionPopup();
}

function _updateStickerMentionFromInput() {
  const ui = _getCopilotEls();
  if (!ui.input) return;
  const val = ui.input.value || "";
  const cursor = ui.input.selectionStart ?? val.length;
  const prefix = val.slice(0, cursor);
  const match = prefix.match(/(?:^|\s)#([^\s#]{0,20})$/);
  if (!match) {
    closeStickerMentionPopup();
    return;
  }
  const hashPos = cursor - match[1].length - 1;
  const candidates = filterStickerMentionCandidates(state.stickers, match[1], 8);
  if (candidates.length === 0) {
    closeStickerMentionPopup();
    return;
  }
  stickerCopilotState.mentionOpen = true;
  stickerCopilotState.mentionStart = hashPos;
  stickerCopilotState.mentionCandidates = candidates;
  stickerCopilotState.mentionActiveIdx = 0;
  _renderStickerMentionPopup();
}

function bindStickerCopilotEvents() {
  if (stickerCopilotState.eventsBound) return;
  stickerCopilotState.eventsBound = true;
  const ui = _getCopilotEls();

  if (!stickerCopilotState.resizerController && ui.workspace && ui.resizer) {
    stickerCopilotState.resizerController = createStickerCopilotResizerController({
      workspace: ui.workspace,
      panel: ui.panel,
      resizer: ui.resizer,
    });
  }

  if (ui.toggleBtn) {
    ui.toggleBtn.addEventListener("click", () => {
      setStickerCopilotOpen(!stickerCopilotState.open);
    });
  }
  if (ui.closeBtn) {
    ui.closeBtn.addEventListener("click", () => {
      setStickerCopilotOpen(false);
    });
  }
  if (els.btnStickerSelectAllFiltered) {
    els.btnStickerSelectAllFiltered.addEventListener("click", () => {
      if (
        !isStickerListSyncedWithFilter(
          state.stickersLoaded,
          state.stickerLastFilterKey,
          getStickerFilterKey(),
          state.stickerListLoading
        )
      ) {
        showToast("列表正在同步筛选条件，请稍候再全选。", "info");
        return;
      }
      const allIds = selectAllFilteredStickerIds(state.stickers);
      if (allIds.length === 0) return;
      state.stickerSelectedIds = new Set(allIds);
      state.stickerLastSelectedId = allIds[allIds.length - 1];
      _syncAllRenderedStickerSelectionDom();
      syncStickerBatchBarDom();
      showToast(`已选中全部筛选结果共 ${allIds.length} 张表情包。`, "info", 2200);
    });
  }
  if (els.btnStickerBatchCopilot) {
    els.btnStickerBatchCopilot.addEventListener("click", () => {
      const ids = Array.from(state.stickerSelectedIds);
      if (ids.length === 0) {
        showToast("请先勾选要发给助手的表情包。", "warning");
        return;
      }
      quoteStickersToCopilot(ids, { focus: true });
    });
  }
  if (els.stickerModalQuoteBtn) {
    els.stickerModalQuoteBtn.addEventListener("click", () => {
      const sid = Number(state.stickerModal?.id);
      if (!Number.isSafeInteger(sid) || sid <= 0) return;
      closeStickerModal();
      quoteStickersToCopilot([sid], { focus: true });
    });
  }
  if (ui.sessionSelect) {
    ui.sessionSelect.addEventListener("change", () => {
      void selectStickerCopilotSession(ui.sessionSelect.value);
    });
  }
  if (ui.newBtn) {
    ui.newBtn.addEventListener("click", () => {
      void createStickerCopilotSession({
        modelPresetId: ui.modelSelect?.value || "",
        autoApply: Boolean(ui.autoApply?.checked),
      });
    });
  }
  if (ui.deleteBtn) {
    ui.deleteBtn.addEventListener("click", () => {
      void deleteActiveStickerCopilotSession();
    });
  }
  if (ui.modelSelect) {
    ui.modelSelect.addEventListener("change", () => {
      void patchActiveStickerCopilotSession({
        model_preset_id: ui.modelSelect.value || "",
      });
    });
  }
  if (ui.autoApply) {
    ui.autoApply.addEventListener("change", () => {
      void patchActiveStickerCopilotSession({
        auto_apply: Boolean(ui.autoApply.checked),
      });
    });
  }
  if (ui.sendBtn) {
    ui.sendBtn.addEventListener("click", () => {
      void sendStickerCopilotMessage();
    });
  }
  if (ui.stopBtn) {
    ui.stopBtn.addEventListener("click", () => {
      if (stickerCopilotState.abortController) {
        stickerCopilotState.abortController.abort();
      }
    });
  }
  if (ui.input) {
    ui.input.addEventListener("input", () => {
      _updateStickerMentionFromInput();
    });
    ui.input.addEventListener("blur", () => {
      setTimeout(() => closeStickerMentionPopup(), 150);
    });
    ui.input.addEventListener("keydown", (ev) => {
      if (isImeComposingKeyEvent(ev)) return;
      if (stickerCopilotState.mentionOpen) {
        const len = stickerCopilotState.mentionCandidates.length;
        if (ev.key === "ArrowDown") {
          ev.preventDefault();
          stickerCopilotState.mentionActiveIdx =
            (stickerCopilotState.mentionActiveIdx + 1) % Math.max(1, len);
          _renderStickerMentionPopup();
          return;
        }
        if (ev.key === "ArrowUp") {
          ev.preventDefault();
          stickerCopilotState.mentionActiveIdx =
            (stickerCopilotState.mentionActiveIdx - 1 + len) % Math.max(1, len);
          _renderStickerMentionPopup();
          return;
        }
        if (ev.key === "Enter" || ev.key === "Tab") {
          ev.preventDefault();
          const chosen =
            stickerCopilotState.mentionCandidates[
              stickerCopilotState.mentionActiveIdx
            ];
          if (chosen) _selectStickerMentionCandidate(chosen);
          return;
        }
        if (ev.key === "Escape") {
          ev.preventDefault();
          closeStickerMentionPopup();
          return;
        }
      }
      if (shouldSubmitOnEnterKey(ev, { multiline: true })) {
        ev.preventDefault();
        void sendStickerCopilotMessage();
      }
    });
  }
}

// === Reply Reference Library (PR #121) ===

const REPLY_REF_IMPORT_BATCH_SIZE = 200;
const REPLY_REF_IMPORT_MAX_BYTES = 750 * 1024;

export function parseReplyRefKeywords(raw) {
  if (typeof raw !== "string") return [];
  const parts = raw.split(/\r?\n/g);
  const out = [];
  const seen = new Set();
  for (const part of parts) {
    const s = part.trim();
    if (!s) continue;
    const key = s.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(s);
  }
  return out;
}

export function formatReplyRefKeywordsForInput(keywords) {
  if (!Array.isArray(keywords) || keywords.length === 0) return "";
  return keywords
    .map((k) => String(k || "").trim())
    .filter(Boolean)
    .join("\n");
}

export function parseReplyRefVariants(raw) {
  if (typeof raw !== "string") return [];
  return raw
    .split(/\r?\n/g)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
}

export function formatReplyRefMatchLabel(hit) {
  if (!hit || typeof hit !== "object") return "情景参考";
  const title = String(hit.title || `#${hit.id ?? ""}`).trim() || "情景参考";
  const src = hit.match_source === "vector" ? "向量" : "关键词";
  const mode = hit.mode === "prefer" ? "优先" : "软参考";
  const scorePart =
    hit.match_source === "vector" && typeof hit.score === "number"
      ? ` ${hit.score.toFixed(2)}`
      : "";
  return `「${title}」· ${src}${scorePart} · ${mode}`;
}

export const replyRefsState = {
  items: [],
  loaded: false,
  loading: false,
  loadSeq: 0,
  filterPersona: "__all__",
  searchQuery: "",
  searchTimer: null,
  modalOpen: false,
  modalSessionSeq: 0,
  editingId: null,
  origKeywordsText: null,
  origVariantsText: null,
  pendingIds: new Set(),
  eventsBound: false,
};

function _getRrEls() {
  if (typeof document === "undefined") return {};
  return {
    panel: document.getElementById("reply-refs-panel"),
    count: document.getElementById("reply-refs-count"),
    filterPersona: document.getElementById("reply-refs-filter-persona"),
    search: document.getElementById("reply-refs-search"),
    btnImport: document.getElementById("btn-reply-refs-import"),
    importFile: document.getElementById("reply-refs-import-file"),
    btnExport: document.getElementById("btn-reply-refs-export"),
    btnNew: document.getElementById("btn-reply-refs-new"),
    list: document.getElementById("reply-refs-list"),
    modal: document.getElementById("reply-ref-modal"),
    modalTitle: document.getElementById("reply-ref-modal-title"),
    form: document.getElementById("reply-ref-form"),
    fieldTitle: document.getElementById("rr-field-title"),
    fieldSituation: document.getElementById("rr-field-situation"),
    fieldKeywords: document.getElementById("rr-field-keywords"),
    fieldVariants: document.getElementById("rr-field-variants"),
    fieldPersona: document.getElementById("rr-field-persona"),
    fieldMode: document.getElementById("rr-field-mode"),
    fieldProbability: document.getElementById("rr-field-probability"),
    fieldCooldown: document.getElementById("rr-field-cooldown"),
    fieldEnabled: document.getElementById("rr-field-enabled"),
    modalError: document.getElementById("reply-ref-modal-error"),
    modalCancel: document.getElementById("reply-ref-modal-cancel"),
    modalSave: document.getElementById("reply-ref-modal-save"),
  };
}

function _rrToast(message, variant = "info") {
  if (typeof window !== "undefined" && els?.toastContainer) {
    showToast(message, variant);
  }
}

function _setReplyRefModalError(msg) {
  const rrEls = _getRrEls();
  if (!rrEls.modalError) return;
  if (!msg) {
    rrEls.modalError.textContent = "";
    rrEls.modalError.classList.add("hidden");
  } else {
    rrEls.modalError.textContent = String(msg);
    rrEls.modalError.classList.remove("hidden");
  }
}

function syncReplyRefPersonaOptions(preservedPersonaId = "") {
  const rrEls = _getRrEls();
  const personas = Array.isArray(state.personas) ? state.personas : [];

  if (rrEls.filterPersona) {
    const cur =
      rrEls.filterPersona.value || replyRefsState.filterPersona || "__all__";
    rrEls.filterPersona.replaceChildren();
    const optAll = document.createElement("option");
    optAll.value = "__all__";
    optAll.textContent = "全部作用域";
    const optGlobal = document.createElement("option");
    optGlobal.value = "__global__";
    optGlobal.textContent = "仅全局通用";
    rrEls.filterPersona.append(optAll, optGlobal);
    for (const p of personas) {
      const pid = String(p.persona_id || "").trim();
      if (!pid) continue;
      const opt = document.createElement("option");
      opt.value = pid;
      opt.textContent = p.name ? `${p.name} (${pid})` : pid;
      rrEls.filterPersona.appendChild(opt);
    }
    const validVals = new Set(
      Array.from(rrEls.filterPersona.options).map((o) => o.value)
    );
    rrEls.filterPersona.value = validVals.has(cur) ? cur : "__all__";
    replyRefsState.filterPersona = rrEls.filterPersona.value;
  }

  if (rrEls.fieldPersona) {
    const targetPid =
      preservedPersonaId !== ""
        ? String(preservedPersonaId).trim()
        : String(rrEls.fieldPersona.value || "").trim();
    rrEls.fieldPersona.replaceChildren();
    const optGlobal = document.createElement("option");
    optGlobal.value = "";
    optGlobal.textContent = "全局通用（所有人设生效）";
    rrEls.fieldPersona.appendChild(optGlobal);
    const knownIds = new Set([""]);
    for (const p of personas) {
      const pid = String(p.persona_id || "").trim();
      if (!pid) continue;
      knownIds.add(pid);
      const opt = document.createElement("option");
      opt.value = pid;
      opt.textContent = p.name ? `${p.name} (${pid})` : pid;
      rrEls.fieldPersona.appendChild(opt);
    }
    if (targetPid && !knownIds.has(targetPid)) {
      const optMissing = document.createElement("option");
      optMissing.value = targetPid;
      optMissing.textContent = `人设不存在（${targetPid}）`;
      rrEls.fieldPersona.appendChild(optMissing);
    }
    rrEls.fieldPersona.value = targetPid;
  }
}

export function resolveReplyRefPersonaLabel(personaId) {
  const pid = String(personaId || "").trim();
  if (!pid) return "全局通用";
  const personas = Array.isArray(state.personas) ? state.personas : [];
  const found = personas.find((p) => String(p.persona_id || "").trim() === pid);
  if (!found) return `人设不存在 (${pid})`;
  return found.name ? `${found.name} (${pid})` : pid;
}

function _resolvePersonaLabel(personaId) {
  return resolveReplyRefPersonaLabel(personaId);
}

function renderReplyRefsList() {
  const rrEls = _getRrEls();
  if (rrEls.count) {
    rrEls.count.textContent = `${replyRefsState.items.length} 条`;
  }
  if (!rrEls.list) return;
  rrEls.list.replaceChildren();

  if (replyRefsState.loading && !replyRefsState.loaded) {
    const loading = document.createElement("div");
    loading.className = "loading-state";
    loading.textContent = "正在加载回复参考库...";
    rrEls.list.appendChild(loading);
    return;
  }

  if (!replyRefsState.items.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent =
      replyRefsState.searchQuery || replyRefsState.filterPersona !== "__all__"
        ? "当前筛选条件下没有匹配的回复参考条目。"
        : "尚未添加情景玩梗 / 回复参考条目，点击右上角「+ 新建参考」或「追加导入 JSON」开始配置。";
    rrEls.list.appendChild(empty);
    return;
  }

  for (const item of replyRefsState.items) {
    const isPending = replyRefsState.pendingIds.has(item.id);
    const card = document.createElement("article");
    card.className = `reply-ref-card${item.enabled ? "" : " is-disabled"}`;

    const header = document.createElement("div");
    header.className = "reply-ref-card-header";
    const titleEl = document.createElement("div");
    titleEl.className = "reply-ref-card-title";
    titleEl.textContent = item.title || `#${item.id}`;
    const badges = document.createElement("div");
    badges.className = "reply-ref-badges";

    const modeBadge = document.createElement("span");
    modeBadge.className = `reply-ref-badge${item.mode === "prefer" ? " mode-prefer" : ""}`;
    modeBadge.textContent = item.mode === "prefer" ? "优先参考" : "软参考";
    badges.appendChild(modeBadge);

    const scopeBadge = document.createElement("span");
    scopeBadge.className = "reply-ref-badge";
    scopeBadge.textContent = _resolvePersonaLabel(item.persona_id);
    badges.appendChild(scopeBadge);

    if (!item.enabled) {
      const disBadge = document.createElement("span");
      disBadge.className = "reply-ref-badge";
      disBadge.textContent = "已停用";
      badges.appendChild(disBadge);
    }

    header.append(titleEl, badges);
    card.appendChild(header);

    const sitEl = document.createElement("div");
    sitEl.className = "reply-ref-situation";
    sitEl.textContent = item.situation || "";
    card.appendChild(sitEl);

    if (Array.isArray(item.keywords) && item.keywords.length > 0) {
      const kwRow = document.createElement("div");
      kwRow.className = "reply-ref-keywords";
      for (const kw of item.keywords) {
        const chip = document.createElement("span");
        chip.className = "reply-ref-kw-chip";
        chip.textContent = kw;
        kwRow.appendChild(chip);
      }
      card.appendChild(kwRow);
    }

    if (Array.isArray(item.variants) && item.variants.length > 0) {
      const ul = document.createElement("ul");
      ul.className = "reply-ref-variants";
      const previewList = item.variants.slice(0, 3);
      for (const v of previewList) {
        const li = document.createElement("li");
        li.textContent = v;
        ul.appendChild(li);
      }
      if (item.variants.length > 3) {
        const moreLi = document.createElement("li");
        moreLi.className = "reply-ref-meta-text";
        moreLi.textContent = `… 共 ${item.variants.length} 条参考话术`;
        ul.appendChild(moreLi);
      }
      card.appendChild(ul);
    }

    const footer = document.createElement("div");
    footer.className = "reply-ref-card-footer";
    const meta = document.createElement("span");
    meta.className = "reply-ref-meta-text";
    const probPct = Math.round(Number(item.probability ?? 1) * 100);
    const cdSec = Number(item.cooldown_seconds ?? 0);
    const embMark = item.has_embedding ? " · 向量就绪" : "";
    meta.textContent = `概率 ${probPct}% · 冷却 ${cdSec}s${embMark}`;

    const actions = document.createElement("div");
    actions.className = "reply-ref-card-actions";

    const btnToggle = document.createElement("button");
    btnToggle.type = "button";
    btnToggle.className = "btn btn-secondary btn-sm";
    btnToggle.textContent = item.enabled ? "停用" : "启用";
    btnToggle.disabled = isPending;
    btnToggle.addEventListener("click", () => {
      void toggleReplyRefEnabled(item);
    });

    const btnEdit = document.createElement("button");
    btnEdit.type = "button";
    btnEdit.className = "btn btn-secondary btn-sm";
    btnEdit.textContent = "编辑";
    btnEdit.disabled = isPending;
    btnEdit.addEventListener("click", () => openReplyRefModal(item));

    const btnDel = document.createElement("button");
    btnDel.type = "button";
    btnDel.className = "btn btn-danger btn-sm";
    btnDel.textContent = "删除";
    btnDel.disabled = isPending;
    btnDel.addEventListener("click", () => {
      void deleteReplyRefItem(item);
    });

    actions.append(btnToggle, btnEdit, btnDel);
    footer.append(meta, actions);
    card.appendChild(footer);
    rrEls.list.appendChild(card);
  }
}

export async function loadReplyRefs() {
  const reqSeq = ++replyRefsState.loadSeq;
  replyRefsState.loading = true;
  if (!replyRefsState.loaded) {
    renderReplyRefsList();
  }
  try {
    const params = new URLSearchParams();
    if (replyRefsState.filterPersona && replyRefsState.filterPersona !== "__all__") {
      params.set("persona_id", replyRefsState.filterPersona);
    }
    if (replyRefsState.searchQuery.trim()) {
      params.set("q", replyRefsState.searchQuery.trim());
    }
    const qs = params.toString();
    const res = await apiFetch(`/api/reply-refs${qs ? `?${qs}` : ""}`);
    if (reqSeq !== replyRefsState.loadSeq) {
      return false;
    }
    if (res.status === 401) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return false;
    }
    if (!res.ok || !res.data) {
      _rrToast(res.data?.detail || "加载回复参考库失败。", "danger");
      return false;
    }
    replyRefsState.items = Array.isArray(res.data.items) ? res.data.items : [];
    replyRefsState.loaded = true;
    renderReplyRefsList();
    return true;
  } catch (err) {
    if (reqSeq !== replyRefsState.loadSeq) {
      return false;
    }
    _rrToast(
      `加载回复参考库失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
    return false;
  } finally {
    if (reqSeq === replyRefsState.loadSeq) {
      replyRefsState.loading = false;
    }
  }
}

export function openReplyRefModal(item) {
  const rrEls = _getRrEls();
  if (!rrEls.modal) return;
  const isEdit = Boolean(item && typeof item.id === "number");
  const preservedPid = isEdit ? String(item.persona_id || "").trim() : "";
  syncReplyRefPersonaOptions(preservedPid);
  _setReplyRefModalError("");
  replyRefsState.modalSessionSeq += 1;
  replyRefsState.editingId = isEdit ? item.id : null;
  replyRefsState.modalOpen = true;
  if (rrEls.modalSave) rrEls.modalSave.disabled = false;
  if (rrEls.modalTitle) {
    rrEls.modalTitle.textContent = isEdit ? "编辑情景回复参考" : "新建情景回复参考";
  }
  if (rrEls.fieldTitle) rrEls.fieldTitle.value = isEdit ? String(item.title || "") : "";
  if (rrEls.fieldSituation) {
    rrEls.fieldSituation.value = isEdit ? String(item.situation || "") : "";
  }
  const initialKwText =
    isEdit && Array.isArray(item.keywords)
      ? formatReplyRefKeywordsForInput(item.keywords)
      : "";
  const initialVarText =
    isEdit && Array.isArray(item.variants) ? item.variants.join("\n") : "";
  replyRefsState.origKeywordsText = isEdit ? initialKwText : null;
  replyRefsState.origVariantsText = isEdit ? initialVarText : null;
  if (rrEls.fieldKeywords) {
    rrEls.fieldKeywords.value = initialKwText;
  }
  if (rrEls.fieldVariants) {
    rrEls.fieldVariants.value = initialVarText;
  }
  if (rrEls.fieldPersona) {
    rrEls.fieldPersona.value = preservedPid;
  }
  if (rrEls.fieldMode) {
    rrEls.fieldMode.value = isEdit && item.mode === "prefer" ? "prefer" : "soft";
  }
  if (rrEls.fieldProbability) {
    rrEls.fieldProbability.value = isEdit ? String(item.probability ?? 1) : "1";
  }
  if (rrEls.fieldCooldown) {
    rrEls.fieldCooldown.value = isEdit ? String(item.cooldown_seconds ?? 0) : "0";
  }
  if (rrEls.fieldEnabled) {
    rrEls.fieldEnabled.checked = isEdit ? Boolean(item.enabled) : true;
  }
  rrEls.modal.classList.remove("hidden");
  rrEls.fieldTitle?.focus();
}

export function closeReplyRefModal() {
  const rrEls = _getRrEls();
  replyRefsState.modalSessionSeq += 1;
  replyRefsState.modalOpen = false;
  replyRefsState.editingId = null;
  replyRefsState.origKeywordsText = null;
  replyRefsState.origVariantsText = null;
  _setReplyRefModalError("");
  if (rrEls.modalSave) rrEls.modalSave.disabled = false;
  rrEls.modal?.classList.add("hidden");
}

export async function handleReplyRefFormSubmit(ev) {
  ev?.preventDefault?.();
  const rrEls = _getRrEls();
  _setReplyRefModalError("");
  const submitSeq = replyRefsState.modalSessionSeq;
  const editingId = replyRefsState.editingId;
  const isEdit = editingId !== null;
  if (isEdit && replyRefsState.pendingIds.has(editingId)) {
    return false;
  }

  const title = String(rrEls.fieldTitle?.value || "").trim();
  const situation = String(rrEls.fieldSituation?.value || "").trim();
  const rawKeywordsText = String(rrEls.fieldKeywords?.value || "");
  const rawVariantsText = String(rrEls.fieldVariants?.value || "");
  const keywordsUnchanged =
    isEdit &&
    replyRefsState.origKeywordsText !== null &&
    rawKeywordsText === replyRefsState.origKeywordsText;
  const variantsUnchanged =
    isEdit &&
    replyRefsState.origVariantsText !== null &&
    rawVariantsText === replyRefsState.origVariantsText;
  const keywords = parseReplyRefKeywords(rawKeywordsText);
  const variants = parseReplyRefVariants(rawVariantsText);
  const personaId = String(rrEls.fieldPersona?.value || "").trim();
  const mode = String(rrEls.fieldMode?.value || "soft").trim();
  const rawProbStr = String(rrEls.fieldProbability?.value ?? "").trim();
  const rawCdStr = String(rrEls.fieldCooldown?.value ?? "").trim();
  const enabled = Boolean(rrEls.fieldEnabled?.checked ?? true);

  if (!title) {
    _setReplyRefModalError("请填写场景标题。");
    return false;
  }
  if (!situation) {
    _setReplyRefModalError("请填写触发场景描述。");
    return false;
  }
  if (!variantsUnchanged) {
    if (!variants.length) {
      _setReplyRefModalError("请至少填写 1 条参考回复话术（每行一条）。");
      return false;
    }
    if (variants.length > 10) {
      _setReplyRefModalError("参考回复话术最多支持 10 条。");
      return false;
    }
  }
  if (rawProbStr === "") {
    _setReplyRefModalError("请填写触发概率（0.0 ~ 1.0）。");
    return false;
  }
  const probability = Number(rawProbStr);
  if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
    _setReplyRefModalError("触发概率必须在 0.0 ~ 1.0 之间。");
    return false;
  }
  if (rawCdStr === "") {
    _setReplyRefModalError("请填写冷却秒数（0 ~ 86400）。");
    return false;
  }
  const cooldownSeconds = Number(rawCdStr);
  if (
    !Number.isInteger(cooldownSeconds) ||
    cooldownSeconds < 0 ||
    cooldownSeconds > 86400
  ) {
    _setReplyRefModalError("冷却秒数必须为 0 ~ 86400 之间的整数。");
    return false;
  }

  const body = {
    title,
    situation,
    persona_id: personaId,
    mode,
    probability,
    cooldown_seconds: cooldownSeconds,
    enabled,
  };
  if (!keywordsUnchanged) {
    body.keywords = keywords;
  }
  if (!variantsUnchanged) {
    body.variants = variants;
  }

  const url = isEdit
    ? `/api/reply-refs/${encodeURIComponent(String(editingId))}`
    : "/api/reply-refs";
  const method = isEdit ? "PUT" : "POST";

  if (rrEls.modalSave) rrEls.modalSave.disabled = true;
  if (isEdit) {
    replyRefsState.pendingIds.add(editingId);
    renderReplyRefsList();
  }
  try {
    const res = await apiFetch(url, { method, body: JSON.stringify(body) });
    if (res.status === 401) {
      if (submitSeq === replyRefsState.modalSessionSeq) {
        openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      }
      return false;
    }
    if (!res.ok) {
      if (submitSeq === replyRefsState.modalSessionSeq) {
        _setReplyRefModalError(res.data?.detail || "保存失败，请检查输入。");
      }
      return false;
    }
    if (submitSeq === replyRefsState.modalSessionSeq) {
      closeReplyRefModal();
    }
    await loadReplyRefs();
    _rrToast(
      isEdit ? `已更新参考「${title}」` : `已新建参考「${title}」`,
      "success"
    );
    return true;
  } catch (err) {
    if (submitSeq === replyRefsState.modalSessionSeq) {
      _setReplyRefModalError(
        `保存失败：${err instanceof Error ? err.message : String(err)}`
      );
    }
    return false;
  } finally {
    if (isEdit) {
      replyRefsState.pendingIds.delete(editingId);
      renderReplyRefsList();
    }
    if (submitSeq === replyRefsState.modalSessionSeq && rrEls.modalSave) {
      rrEls.modalSave.disabled = false;
    }
  }
}

export async function toggleReplyRefEnabled(item) {
  if (!item || typeof item.id !== "number") return false;
  if (replyRefsState.pendingIds.has(item.id)) return false;
  replyRefsState.pendingIds.add(item.id);
  renderReplyRefsList();
  try {
    const res = await apiFetch(
      `/api/reply-refs/${encodeURIComponent(String(item.id))}`,
      {
        method: "PUT",
        body: JSON.stringify({ enabled: !item.enabled }),
      }
    );
    if (res.status === 401) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return false;
    }
    if (!res.ok) {
      _rrToast(res.data?.detail || "切换状态失败。", "danger");
      return false;
    }
    await loadReplyRefs();
    _rrToast(
      !item.enabled ? `已启用「${item.title}」` : `已停用「${item.title}」`,
      "success"
    );
    return true;
  } catch (err) {
    _rrToast(
      `切换状态失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
    return false;
  } finally {
    replyRefsState.pendingIds.delete(item.id);
    renderReplyRefsList();
  }
}

export async function deleteReplyRefItem(item) {
  if (!item || typeof item.id !== "number") return false;
  if (replyRefsState.pendingIds.has(item.id)) return false;
  if (
    typeof window !== "undefined" &&
    !window.confirm(`确定删除参考条目「${item.title}」吗？`)
  ) {
    return false;
  }
  replyRefsState.pendingIds.add(item.id);
  renderReplyRefsList();
  try {
    const res = await apiFetch(
      `/api/reply-refs/${encodeURIComponent(String(item.id))}`,
      {
        method: "DELETE",
      }
    );
    if (res.status === 401) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return false;
    }
    if (!res.ok) {
      _rrToast(res.data?.detail || "删除失败。", "danger");
      return false;
    }
    await loadReplyRefs();
    _rrToast(`已删除参考「${item.title}」`, "success");
    return true;
  } catch (err) {
    _rrToast(
      `删除失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
    return false;
  } finally {
    replyRefsState.pendingIds.delete(item.id);
    renderReplyRefsList();
  }
}

export function buildReplyRefImportBatches(
  items,
  {
    maxItems = REPLY_REF_IMPORT_BATCH_SIZE,
    maxBytes = REPLY_REF_IMPORT_MAX_BYTES,
  } = {}
) {
  const encoder = new TextEncoder();
  const batches = [];
  let cur = [];
  let curBytes = 2; // "[]"
  for (const item of items) {
    const serialized = JSON.stringify(item);
    const itemBytes = encoder.encode(serialized).length;
    const extra = cur.length > 0 ? 1 : 0; // comma
    if (
      cur.length > 0 &&
      (cur.length >= maxItems || curBytes + extra + itemBytes > maxBytes)
    ) {
      batches.push(cur);
      cur = [];
      curBytes = 2;
    }
    cur.push(item);
    curBytes += (cur.length > 1 ? 1 : 0) + itemBytes;
  }
  if (cur.length > 0) {
    batches.push(cur);
  }
  return batches;
}

export async function importReplyRefItemsInBatches(items, opts = {}) {
  const batches = buildReplyRefImportBatches(items, opts);
  let totalImported = 0;
  for (let bIdx = 0; bIdx < batches.length; bIdx += 1) {
    const chunk = batches[bIdx];
    const batchNum = bIdx + 1;
    try {
      const res = await apiFetch("/api/reply-refs/import", {
        method: "POST",
        body: JSON.stringify(chunk),
      });
      if (res.status === 401) {
        if (typeof window !== "undefined") {
          openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
        }
        return {
          ok: false,
          imported: totalImported,
          failedBatch: batchNum,
          unauthorized: true,
          detail: `第 ${batchNum}/${batches.length} 批鉴权失效，已确认导入 ${totalImported} 条，请勿盲目全量重试。`,
        };
      }
      if (!res.ok) {
        return {
          ok: false,
          imported: totalImported,
          failedBatch: batchNum,
          detail: `第 ${batchNum}/${batches.length} 批导入失败（${res.data?.detail || "请求被拒绝"}），已确认导入 ${totalImported} 条，请勿盲目全量重试。`,
        };
      }
      totalImported += Number(res.data?.imported ?? chunk.length);
    } catch (err) {
      return {
        ok: false,
        imported: totalImported,
        failedBatch: batchNum,
        detail: `第 ${batchNum}/${batches.length} 批网络异常（${err instanceof Error ? err.message : String(err)}），已确认导入 ${totalImported} 条，请刷新核对后再决定是否续传，勿盲目全量重试。`,
      };
    }
  }
  return { ok: true, imported: totalImported, batches: batches.length };
}

async function handleReplyRefImportFile(ev) {
  const input = ev.target;
  const file = input?.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    const parsed = JSON.parse(text);
    const payload = Array.isArray(parsed)
      ? parsed
      : parsed && typeof parsed === "object" && Array.isArray(parsed.items)
        ? parsed.items
        : null;
    if (!payload || payload.length === 0) {
      _rrToast(
        '导入文件必须是包含至少 1 条记录的 JSON 数组或 "items" 对象。',
        "danger"
      );
      return;
    }
    const result = await importReplyRefItemsInBatches(payload);
    if (result.imported > 0) {
      await loadReplyRefs();
    }
    if (!result.ok) {
      _rrToast(result.detail || "批量导入失败。", "danger");
      return;
    }
    _rrToast(`成功追加导入 ${result.imported} 条回复参考`, "success");
  } catch (err) {
    _rrToast(
      `导入失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  } finally {
    if (input) input.value = "";
  }
}

async function handleReplyRefExport() {
  try {
    const params = new URLSearchParams();
    if (replyRefsState.filterPersona && replyRefsState.filterPersona !== "__all__") {
      params.set("persona_id", replyRefsState.filterPersona);
    }
    const qs = params.toString();
    const res = await apiFetch(`/api/reply-refs/export${qs ? `?${qs}` : ""}`);
    if (res.status === 401) {
      openAuthModal(getAuthToken() ? "令牌无效或已过期，请重试。" : "");
      return;
    }
    if (!res.ok || !res.data) {
      showToast(res.data?.detail || "导出失败。", "danger");
      return;
    }
    const blob = new Blob([JSON.stringify(res.data, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "spectra-reply-references.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast(`已导出 ${res.data.count ?? 0} 条回复参考`, "success");
  } catch (err) {
    showToast(
      `导出失败：${err instanceof Error ? err.message : String(err)}`,
      "danger"
    );
  }
}

function bindReplyRefsEvents() {
  if (replyRefsState.eventsBound) return;
  replyRefsState.eventsBound = true;
  const rrEls = _getRrEls();
  if (rrEls.filterPersona) {
    rrEls.filterPersona.addEventListener("change", () => {
      replyRefsState.filterPersona = rrEls.filterPersona.value || "__all__";
      void loadReplyRefs();
    });
  }
  if (rrEls.search) {
    rrEls.search.addEventListener("input", () => {
      replyRefsState.searchQuery = rrEls.search.value || "";
      if (replyRefsState.searchTimer) {
        clearTimeout(replyRefsState.searchTimer);
      }
      replyRefsState.searchTimer = setTimeout(() => {
        replyRefsState.searchTimer = null;
        void loadReplyRefs();
      }, 220);
    });
  }
  if (rrEls.btnNew) {
    rrEls.btnNew.addEventListener("click", () => openReplyRefModal(null));
  }
  if (rrEls.btnImport && rrEls.importFile) {
    rrEls.btnImport.addEventListener("click", () => rrEls.importFile.click());
    rrEls.importFile.addEventListener("change", (ev) => {
      void handleReplyRefImportFile(ev);
    });
  }
  if (rrEls.btnExport) {
    rrEls.btnExport.addEventListener("click", () => {
      void handleReplyRefExport();
    });
  }
  if (rrEls.modalCancel) {
    rrEls.modalCancel.addEventListener("click", () => closeReplyRefModal());
  }
  if (rrEls.modal) {
    rrEls.modal.addEventListener("click", (ev) => {
      if (ev.target === rrEls.modal) {
        closeReplyRefModal();
      }
    });
  }
  if (rrEls.form) {
    rrEls.form.addEventListener("submit", (ev) => {
      void handleReplyRefFormSubmit(ev);
    });
  }
}

if (typeof document !== "undefined" && typeof window !== "undefined") {
  void bootstrap();
}
