#!/usr/bin/env python3
"""
AI Learning Hub · 零成本每日多源抓取 + 自动拆解分析优缺点脚本
数据源：Hacker News (Algolia) + GitHub Repos (+ 元数据/README) + Hugging Face Daily Papers + arXiv cs.AI
特点：
1. 仅使用 Python 标准库，无需 pip install。
2. 零 API Key 也能针对每个项目/资讯生成独立的「优点、缺点、技术栈、可复用亮点、上手建议」程序化拆解。
3. 配置可选 LLM_API_KEY（OpenRouter/DeepSeek/Gemini 兼容）后，会基于真实 README 摘要生成更深度的双语优缺点分析。
"""

import base64
import datetime
import json
import os
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = ROOT / "data" / "daily-digest.json"
USER_AGENT = "AI-Learning-Hub-Bot/3.0 (+https://github.com)"

LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://openrouter.ai/api/v1/chat/completions").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "google/gemini-2.0-flash-exp:free").strip()


def http_get(url: str, headers: dict | None = None, timeout: int = 15) -> bytes:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def classify_concept(text: str) -> str:
    s = (text or "").lower()
    if re.search(r"agent|workflow|mcp|autonomous|browser-use|langgraph|crew", s):
        return "agent"
    if re.search(r"rag|vector|retriev|embed|eval|hallucinat|knowledge|ragflow", s):
        return "rag"
    if re.search(r"prompt|cot|voice|writing|dify|assistant|chat", s):
        return "prompt"
    return "model"


def extract_readme_excerpt(full_name: str) -> tuple[str, dict]:
    """拉取真实仓库 README 并提取结构信号。"""
    signals = {
        "has_docker": False,
        "has_pip": False,
        "has_npm": False,
        "has_api_key_mention": False,
        "has_demo": False,
        "code_blocks": 0,
    }
    try:
        data = json.loads(http_get(f"https://api.github.com/repos/{full_name}/readme", timeout=12).decode("utf-8"))
        raw = base64.b64decode(data.get("content", "")).decode("utf-8", errors="ignore")
    except Exception:
        return "", signals

    low = raw.lower()
    signals["has_docker"] = "docker" in low
    signals["has_pip"] = "pip install" in low or "uv pip" in low or "poetry install" in low
    signals["has_npm"] = "npm install" in low or "pnpm install" in low or "yarn add" in low
    signals["has_api_key_mention"] = "api_key" in low or "openai_api_key" in low or ".env" in low
    signals["has_demo"] = "demo" in low or "quickstart" in low or "quick start" in low
    signals["code_blocks"] = raw.count("```") // 2

    # 取前 1200 字纯文本摘要供程序/LLM分析
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", raw)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    return cleaned[:1200].strip(), signals


def analyze_github_repo(repo: dict, readme_text: str, sig: dict) -> dict:
    """基于真实仓库元数据与 README 特征，生成差异化的优缺点拆解。"""
    stars = int(repo.get("stargazers_count") or 0)
    forks = int(repo.get("forks_count") or 0)
    issues = int(repo.get("open_issues_count") or 0)
    lang = repo.get("language") or "多语言"
    lic = (repo.get("license") or {}).get("spdx_id") or ""
    pushed = (repo.get("pushed_at") or repo.get("updated_at") or "")[:10]
    topics = repo.get("topics") or []

    pros: list[str] = []
    cons: list[str] = []
    takeaways: list[str] = []

    # 热度与社区验证
    if stars >= 10000:
        pros.append(f"社区验证度极高（★ {stars:,} / Fork {forks:,}），生态资料与踩坑案例丰富。")
    elif stars >= 1000:
        pros.append(f"具备成熟社区基础（★ {stars:,} / Fork {forks:,}），适合作为参考架构。")
    else:
        pros.append(f"轻量级活跃仓库（★ {stars:,}），代码体量相对更容易通读拆解。")

    # 许可证
    if lic in {"MIT", "Apache-2.0", "BSD-3-Clause", "ISC"}:
        pros.append(f"采用宽松开源协议（{lic}），便于学习、二次开发与商业验证。")
    elif lic in {"GPL-3.0", "AGPL-3.0"}:
        cons.append(f"协议为 {lic}，若闭源商用需注意传染性条款限制。")
    else:
        cons.append("未检测到明确宽松开源协议，商用前需核查仓库 LICENSE。")

    # 维护活跃度
    if pushed:
        try:
            days_ago = (datetime.date.today() - datetime.date.fromisoformat(pushed)).days
            if days_ago <= 30:
                pros.append(f"近期活跃维护（最近更新：{pushed}），依赖兼容性风险较低。")
            elif days_ago >= 180:
                cons.append(f"超过 {days_ago} 天未更新（{pushed}），可能存在旧接口或依赖过期问题。")
        except ValueError:
            pass

    # 问题积压比
    if stars > 0 and issues / max(stars, 1) > 0.05 and issues >= 100:
        cons.append(f"当前积压 {issues:,} 个 Open Issues，部署或升级时可能遇到边界 Bug。")

    # README 安装与上手信号
    if sig["has_docker"]:
        pros.append("提供 Docker 部署说明，环境复现成本较低。")
    if sig["has_pip"] or sig["has_npm"]:
        takeaways.append(f"主要语言为 {lang}，可沿 README 的 {'pip' if sig['has_pip'] else 'npm/pnpm'} 命令跑通最小 Demo。")
    else:
        takeaways.append(f"主要语言为 {lang}，建议先阅读仓库目录结构与核心入口文件。")

    if sig["has_api_key_mention"]:
        cons.append("README 提及 API Key / .env 配置，完整运行可能需要自行准备模型密钥与额度。")
    if sig["code_blocks"] >= 3:
        pros.append(f"文档含 {sig['code_blocks']} 处代码块，示例代码较完整。")
    elif sig["code_blocks"] == 0 and not readme_text:
        cons.append("未提取到完整 README 示例，学习门槛相对偏高。")

    if topics:
        takeaways.append(f"核心标签：{', '.join(topics[:5])}，可按这些关键词横向对比同类项目。")
    if not takeaways:
        takeaways.append("拆解其“输入 → 核心处理流程 → 输出结构”，再用更轻量的脚本复现 MVP。")

    return {
        "metrics": f"★ {stars:,} · Fork {forks:,} · Issues {issues:,} · {lang} · {lic or '无明确协议'}",
        "stack": [lang] + topics[:4],
        "pros": pros[:4],
        "cons": cons[:4] if cons else ["暂无明显静态风险，实际落地仍需结合自身成本与部署环境实测。"],
        "takeaways": takeaways[:3],
        "readmeExcerpt": readme_text[:500],
    }


def analyze_news_item(item: dict) -> dict:
    """针对 HN / 论文 / 资讯生成差异化的优缺点与学习拆解。"""
    src = item.get("source", "")
    title = item.get("title_en") or item.get("title") or ""
    summary = item.get("summary_en") or item.get("summary") or ""
    points = int(item.get("points") or 0)
    comments = int(item.get("comments") or 0)
    cid = item.get("conceptId", "model")

    pros: list[str] = []
    cons: list[str] = []
    takeaways: list[str] = []

    if src == "Hacker News":
        if points >= 100 or comments >= 50:
            pros.append(f"社区讨论热度高（{points} 赞 / {comments} 评），通常代表真实工程痛点。")
        else:
            pros.append(f"一线开发者即时分享（{points} 赞 / {comments} 评），适合早期跟踪动向。")
        cons.append("HN 讨论偏观点与早期原型，上线前需回到原帖核实实测基准与成本。")
        takeaways.append("重点阅读评论区质疑点，这些往往正是做成产品的避坑清单。")
    elif src in {"HF Daily Papers", "arXiv cs.AI"}:
        pros.append("具备一手研究来源与方法细节，适合理解技术边界与新范式。")
        cons.append("学术论文通常缺少工程化封装与线上稳定性数据，小白直接复现门槛较高。")
        takeaways.append("跳过复杂公式，优先提取“解决了什么旧问题 + 基准提升了多少 + 是否有开源代码”。")
    else:
        pros.append("聚焦具体场景与机制拆解，便于快速建立直觉。")
        cons.append("二手解读可能省略局限条件，关键数据需点击原文交叉核对。")

    concept_tips = {
        "agent": "可拆解其“规划→工具调用→校验失败重试”的循环边界。",
        "rag": "重点看它的切片策略、引用标注方式以及无答案时的拒答机制。",
        "prompt": "提炼其可复用的角色、输入槽位与输出格式模板。",
        "model": "评估在你的场景里是否真的需要旗舰模型，还是轻量模型即可达标。",
    }
    takeaways.append(concept_tips.get(cid, concept_tips["model"]))

    return {
        "metrics": f"{src} · 主题：{cid.upper()} · {item.get('date', '')}",
        "stack": [cid.upper(), src],
        "pros": pros,
        "cons": cons,
        "takeaways": takeaways,
        "readmeExcerpt": summary,
    }


def fetch_github_ai(limit: int = 8) -> list[dict]:
    url = (
        "https://api.github.com/search/repositories"
        f"?q=topic%3Aai-agent&sort=stars&order=desc&per_page={limit}"
    )
    data = json.loads(http_get(url).decode("utf-8"))
    items = []
    for r in data.get("items", []):
        full_name = r.get("full_name", "")
        desc = (r.get("description") or "Open-source AI repository").strip()
        cid = classify_concept(f"{full_name} {desc} {' '.join(r.get('topics', []))}")
        readme_text, sig = extract_readme_excerpt(full_name)
        analysis = analyze_github_repo(r, readme_text, sig)
        items.append({
            "id": f"gh-{r.get('id')}",
            "source": "GitHub",
            "date": (r.get("pushed_at") or r.get("updated_at") or "")[:10],
            "title": full_name,
            "title_en": full_name,
            "summary": desc,
            "summary_en": desc,
            "url": r.get("html_url", ""),
            "conceptId": cid,
            "analysis": analysis,
        })
    return items


def fetch_hacker_news(limit: int = 6) -> list[dict]:
    url = f"https://hn.algolia.com/api/v1/search_by_date?query=AI%20LLM%20Agent&tags=story&hitsPerPage={limit}"
    data = json.loads(http_get(url).decode("utf-8"))
    items = []
    for h in data.get("hits", []):
        title = (h.get("title") or "").strip()
        if not title:
            continue
        cid = classify_concept(title)
        row = {
            "id": f"hn-{h.get('objectID')}",
            "source": "Hacker News",
            "date": (h.get("created_at") or "")[:10],
            "title": title,
            "title_en": title,
            "summary": f"{h.get('points') or 0} 赞 · {h.get('num_comments') or 0} 讨论",
            "summary_en": f"{h.get('points') or 0} points · {h.get('num_comments') or 0} comments",
            "points": h.get("points") or 0,
            "comments": h.get("num_comments") or 0,
            "url": h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
            "conceptId": cid,
        }
        row["analysis"] = analyze_news_item(row)
        items.append(row)
    return items


def fetch_hf_daily_papers(limit: int = 5) -> list[dict]:
    data = json.loads(http_get("https://huggingface.co/api/daily_papers").decode("utf-8"))
    items = []
    for entry in data[:limit]:
        paper = entry.get("paper") or {}
        title = (paper.get("title") or entry.get("title") or "").strip()
        summary = (paper.get("summary") or "").strip().replace("\n", " ")[:260]
        pid = paper.get("id") or ""
        if not title:
            continue
        cid = classify_concept(f"{title} {summary}")
        row = {
            "id": f"hf-{pid or abs(hash(title))}",
            "source": "HF Daily Papers",
            "date": (entry.get("publishedAt") or "")[:10],
            "title": title,
            "title_en": title,
            "summary": summary,
            "summary_en": summary,
            "url": f"https://huggingface.co/papers/{pid}" if pid else "https://huggingface.co/papers",
            "conceptId": cid,
        }
        row["analysis"] = analyze_news_item(row)
        items.append(row)
    return items


def fetch_arxiv_ai(limit: int = 4) -> list[dict]:
    raw = http_get("https://export.arxiv.org/rss/cs.AI")
    root = ET.fromstring(raw)
    items = []
    for node in root.findall(".//item")[:limit]:
        title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()
        desc = re.sub(r"<[^>]+>", "", node.findtext("description") or "").strip()[:260]
        if not title:
            continue
        cid = classify_concept(f"{title} {desc}")
        row = {
            "id": f"arxiv-{abs(hash(link or title))}",
            "source": "arXiv cs.AI",
            "date": datetime.date.today().isoformat(),
            "title": title,
            "title_en": title,
            "summary": desc,
            "summary_en": desc,
            "url": link,
            "conceptId": cid,
        }
        row["analysis"] = analyze_news_item(row)
        items.append(row)
    return items


def enrich_with_llm(items: list[dict]) -> list[dict]:
    """若配置 LLM_API_KEY，则基于真实 README/摘要生成中文深度优缺点；否则保留程序化拆解。"""
    if not LLM_API_KEY or not items:
        return items

    compact = [
        {
            "id": x["id"],
            "source": x["source"],
            "title": x["title_en"],
            "summary": x["summary_en"],
            "excerpt": (x.get("analysis") or {}).get("readmeExcerpt", "")[:400],
        }
        for x in items
    ]
    prompt = (
        "请基于每个条目的真实内容，为 AI 小白与产品经理做差异化拆解，严格返回 JSON 数组，"
        "每项包含：id, summary_zh(50字内), pros(2-3条具体优点字符串数组), cons(2-3条具体缺点/风险字符串数组), takeaways(2条可复用学习点数组)。\n"
        + json.dumps(compact, ensure_ascii=False)
    )
    payload = json.dumps({
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": "你是严谨的开源项目与 AI 资讯分析师，只输出合法 JSON 数组。"},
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
        with urllib.request.urlopen(req, timeout=50) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            content = re.sub(r"^```(?:json)?|```$", "", body["choices"][0]["message"]["content"].strip(), flags=re.S).strip()
            enriched = {r["id"]: r for r in json.loads(content) if isinstance(r, dict) and "id" in r}
            out = []
            for x in items:
                hit = enriched.get(x["id"])
                if hit:
                    an = dict(x.get("analysis") or {})
                    an["pros"] = hit.get("pros") or an.get("pros", [])
                    an["cons"] = hit.get("cons") or an.get("cons", [])
                    an["takeaways"] = hit.get("takeaways") or an.get("takeaways", [])
                    x = {**x, "summary": hit.get("summary_zh") or x["summary"], "analysis": an}
                out.append(x)
            return out
    except Exception as exc:
        print(f"[warn] LLM enrichment failed ({exc}), keeping programmatic analysis.")
        return items


def main() -> None:
    collected: list[dict] = []
    for name, fn in [
        ("GitHub", fetch_github_ai),
        ("Hacker News", fetch_hacker_news),
        ("HF Daily Papers", fetch_hf_daily_papers),
        ("arXiv", fetch_arxiv_ai),
    ]:
        try:
            rows = fn()
            print(f"[ok] {name}: {len(rows)} items")
            collected.extend(rows)
        except Exception as exc:
            print(f"[warn] {name} fetch failed: {exc}")

    seen = set()
    unique = []
    for item in collected:
        k = item.get("url") or item.get("id")
        if k not in seen:
            seen.add(k)
            unique.append(item)

    final_items = enrich_with_llm(unique[:20])
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(
        json.dumps(
            {
                "updatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "mode": "llm+programmatic" if LLM_API_KEY else "programmatic-analyzer",
                "count": len(final_items),
                "items": final_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[done] Wrote {len(final_items)} analyzed items to {OUT_FILE}")


if __name__ == "__main__":
    main()