#!/usr/bin/env python3
"""
AI Learning Hub · 零成本每日多源抓取 + 双语总结脚本
数据源：Hacker News (Algolia) + GitHub Trending AI + Hugging Face Daily Papers + arXiv cs.AI
特点：
1. 仅使用 Python 标准库，无需 pip install 第三方包。
2. 零依赖运行：未配置 LLM_API_KEY 时自动使用规则分类与结构化双语模板；
   配置任意 OpenAI 兼容免费/低成本接口（如 OpenRouter/DeepSeek/Gemini）后自动生成深度双语摘要。
3. 自动按 URL 去重，输出标准 data/daily-digest.json，供前端直接加载。
"""

import datetime
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = ROOT / "data" / "daily-digest.json"
USER_AGENT = "AI-Learning-Hub-Bot/2.0 (+https://github.com)"

LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://openrouter.ai/api/v1/chat/completions").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "google/gemini-2.0-flash-exp:free").strip()


def http_get(url: str, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def classify_concept(text: str) -> tuple[str, str]:
    s = (text or "").lower()
    if re.search(r"agent|workflow|mcp|autonomous|tool|claude code|cursor|langgraph", s):
        return "agent", "competitor-analyzer"
    if re.search(r"rag|vector|retriev|embed|eval|hallucinat|knowledge|search", s):
        return "rag", "news-digest"
    if re.search(r"prompt|cot|voice|writing|chat|ux|assistant", s):
        return "prompt", "support-helper"
    return "model", "news-digest"


def fetch_hacker_news(limit: int = 8) -> list[dict]:
    url = f"https://hn.algolia.com/api/v1/search_by_date?query=AI+LLM+Agent&tags=story&hitsPerPage={limit}"
    data = json.loads(http_get(url).decode("utf-8"))
    items = []
    for h in data.get("hits", []):
        title = (h.get("title") or "").strip()
        if not title:
            continue
        cid, bp = classify_concept(title)
        items.append({
            "id": f"hn-{h.get('objectID')}",
            "source": "Hacker News",
            "date": (h.get("created_at") or "")[:10],
            "title_en": title,
            "summary_en": f"{h.get('points') or 0} points · {h.get('num_comments') or 0} comments on HN.",
            "url": h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
            "conceptId": cid,
            "blueprintId": bp,
        })
    return items


def fetch_github_ai(limit: int = 8) -> list[dict]:
    url = (
        "https://api.github.com/search/repositories"
        f"?q=topic:ai-agent+OR+topic:llm+stars:>300&sort=updated&order=desc&per_page={limit}"
    )
    data = json.loads(http_get(url).decode("utf-8"))
    items = []
    for r in data.get("items", []):
        desc = (r.get("description") or "Open-source AI repository").strip()
        cid, bp = classify_concept(f"{r.get('name', '')} {desc} {' '.join(r.get('topics', []))}")
        items.append({
            "id": f"gh-{r.get('id')}",
            "source": "GitHub",
            "date": (r.get("updated_at") or "")[:10],
            "title_en": f"{r.get('full_name')} (★ {r.get('stargazers_count', 0):,})",
            "summary_en": desc,
            "url": r.get("html_url", ""),
            "conceptId": cid,
            "blueprintId": bp,
        })
    return items


def fetch_hf_daily_papers(limit: int = 6) -> list[dict]:
    url = "https://huggingface.co/api/daily_papers"
    data = json.loads(http_get(url).decode("utf-8"))
    items = []
    for entry in data[:limit]:
        paper = entry.get("paper") or {}
        title = (paper.get("title") or entry.get("title") or "").strip()
        summary = (paper.get("summary") or "").strip().replace("\n", " ")[:220]
        pid = paper.get("id") or ""
        if not title:
            continue
        cid, bp = classify_concept(f"{title} {summary}")
        items.append({
            "id": f"hf-{pid or abs(hash(title))}",
            "source": "HF Daily Papers",
            "date": (entry.get("publishedAt") or "")[:10],
            "title_en": title,
            "summary_en": summary,
            "url": f"https://huggingface.co/papers/{pid}" if pid else "https://huggingface.co/papers",
            "conceptId": cid,
            "blueprintId": bp,
        })
    return items


def fetch_arxiv_ai(limit: int = 5) -> list[dict]:
    url = "https://export.arxiv.org/rss/cs.AI"
    raw = http_get(url)
    root = ET.fromstring(raw)
    items = []
    for node in root.findall(".//item")[:limit]:
        title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()
        desc = re.sub(r"<[^>]+>", "", node.findtext("description") or "").strip()[:220]
        if not title:
            continue
        cid, bp = classify_concept(f"{title} {desc}")
        items.append({
            "id": f"arxiv-{abs(hash(link or title))}",
            "source": "arXiv cs.AI",
            "date": datetime.date.today().isoformat(),
            "title_en": title,
            "summary_en": desc,
            "url": link,
            "conceptId": cid,
            "blueprintId": bp,
        })
    return items


def summarize_with_llm(items: list[dict]) -> list[dict]:
    """若配置了 LLM_API_KEY，则批量生成中文标题、通俗解释与产品启发；否则走零成本规则兜底。"""
    if not LLM_API_KEY or not items:
        return [attach_rule_fallback(x) for x in items]

    compact = [
        {"id": x["id"], "title_en": x["title_en"], "summary_en": x["summary_en"]}
        for x in items
    ]
    prompt = (
        "请将以下 AI 资讯逐条整理为面向 AI 小白与产品经理的双语摘要，严格返回 JSON 数组，"
        "每项包含字段：id, title_zh(30字内), summary_zh(60字内), plainExplain(通俗解释), pmInsight(产品启发)。\n"
        + json.dumps(compact, ensure_ascii=False)
    )
    payload = json.dumps({
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": "你是严谨的 AI 产品双语编辑，只输出合法 JSON 数组，不要 Markdown 代码块。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }).encode("utf-8")

    req = urllib.request.Request(
        LLM_API_BASE,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {LLM_API_KEY}",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"].strip()
            content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.S).strip()
            enriched = {row["id"]: row for row in json.loads(content) if isinstance(row, dict) and "id" in row}
            result = []
            for x in items:
                hit = enriched.get(x["id"])
                if hit:
                    result.append({
                        **x,
                        "title": hit.get("title_zh") or x["title_en"],
                        "summary": hit.get("summary_zh") or x["summary_en"],
                        "plainExplain": hit.get("plainExplain") or "",
                        "pmInsight": hit.get("pmInsight") or "",
                    })
                else:
                    result.append(attach_rule_fallback(x))
            return result
    except Exception as exc:
        print(f"[warn] LLM summarize failed ({exc}), falling back to rule mode.")
        return [attach_rule_fallback(x) for x in items]


def attach_rule_fallback(x: dict) -> dict:
    return {
        **x,
        "title": x["title_en"],
        "summary": x["summary_en"],
        "plainExplain": f"来源：{x['source']}，已自动归类至「{x['conceptId']}」学习轨道。",
        "pmInsight": "拆解该项目的输入、处理步骤与输出格式，即可在工坊中快速复现轻量原型。",
    }


def main() -> None:
    collected: list[dict] = []
    for name, fn in [
        ("Hacker News", fetch_hacker_news),
        ("GitHub", fetch_github_ai),
        ("HF Daily Papers", fetch_hf_daily_papers),
        ("arXiv", fetch_arxiv_ai),
    ]:
        try:
            rows = fn()
            print(f"[ok] {name}: {len(rows)} items")
            collected.extend(rows)
        except Exception as exc:
            print(f"[warn] {name} fetch failed: {exc}")

    # URL 去重
    seen = set()
    unique = []
    for item in collected:
        key = item.get("url") or item.get("id")
        if key not in seen:
            seen.add(key)
            unique.append(item)

    enriched = summarize_with_llm(unique[:24])

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": "llm-bilingual" if LLM_API_KEY else "zero-cost-rule",
        "count": len(enriched),
        "items": enriched,
    }
    OUT_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Wrote {len(enriched)} items to {OUT_FILE}")


if __name__ == "__main__":
    main()
