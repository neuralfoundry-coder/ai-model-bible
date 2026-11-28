-- 본문(1~76장)에서 용어집 표제어의 장별 첫 등장 위치에 Typst 색인 표식을 넣는다.
local terms, byfirst = {}, {}
local PART = {"은","는","이","가","을","를","의","에","에서","으로","로","와","과","도","만","까지","부터","이다","입니다","이며","이고","처럼","보다","에게","라는","이라는","란","이란","만으로","과의","와의","에는","으로는","로는","을까","인","들","들은","들이","들을","들의","에도","라고","이라고","같은","형","식","적","적인","적으로"}
local partset = {}; for _, p in ipairs(PART) do partset[p] = true end
local function esc(s) return (s:gsub('\\','\\\\'):gsub('"','\\"')) end
local function load(path)
  for line in io.lines(path) do
    local n, g, k, e = line:match("^(%d+)\t([^\t]*)\t([^\t]*)\t?(.*)$")
    if n then
      local words = {}; for w in k:gmatch("[^ ]+") do words[#words+1] = w end
      local t = {n = tonumber(n), g = g, k = k, e = e, words = words}
      terms[#terms+1] = t
      local f = words[1]; byfirst[f] = byfirst[f] or {}; table.insert(byfirst[f], t)
    end
  end
  for _, l in pairs(byfirst) do table.sort(l, function(a, b) return #a.words > #b.words end) end
end
local function okrest(rest)
  if rest == "" then return true end
  rest = rest:gsub("^[%)%]%.,:;!%?'\"’”·]+", "")
  if rest == "" then return true end
  if rest:match("^[%(%[]") then return false end
  local stripped = rest:gsub("[%)%]%.,:;!%?'\"’”·]+$", "")
  return partset[stripped] == true
end
local active, seen = false, {}
local function mark(t)
  return pandoc.RawInline("typst", string.format('#metadata((n: %d, g: "%s", k: "%s", e: "%s"))<idx>', t.n, esc(t.g), esc(t.k), esc(t.e)))
end
local function scan(inl)
  if not active then return nil end
  local out, i, changed = {}, 1, false
  while i <= #inl do
    local el = inl[i]
    local hit
    if el.t == "Str" then
      -- 첫 단어 후보: 접미가 붙은 경우까지 고려해 앞부분으로 찾기
      local cands = byfirst[el.text]
      local s = el.text
      if not cands then
        -- 조사 분리 시도
        for len = #s - 1, 1, -1 do
          local pre = s:sub(1, len)
          if byfirst[pre] then cands = byfirst[pre]; break end
        end
      end
      if cands then
        for _, t in ipairs(cands) do
          if not seen[t.n] then
            local ok, j = true, i
            for w = 1, #t.words do
              local cur = inl[j]
              if not cur or cur.t ~= "Str" then ok = false break end
              if w < #t.words then
                if cur.text ~= t.words[w] or not (inl[j+1] and inl[j+1].t == "Space") then ok = false break end
                j = j + 2
              else
                local word = t.words[w]
                if cur.text:sub(1, #word) ~= word or not okrest(cur.text:sub(#word + 1)) then ok = false end
              end
            end
            if ok then hit = t break end
          end
        end
      end
    end
    if hit then seen[hit.n] = true; out[#out+1] = mark(hit); changed = true end
    out[#out+1] = el
    i = i + 1
  end
  if changed then return pandoc.Inlines(out) end
end
load(os.getenv("INDEX_TERMS") or "tools/index/terms.tsv")
return {{
  traverse = "topdown",
  Header = function(h)
    if h.level == 1 then
      local id = h.identifier or ""
      active = id:match("^ch%d+$") ~= nil
      seen = {}
    end
    return h, false
  end,
  CodeBlock = function(b) return b, false end,
  Link = function(l) return l, false end,
  Inlines = scan,
}}
