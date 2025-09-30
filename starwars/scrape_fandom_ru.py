import argparse
import time
import requests
from bs4 import BeautifulSoup
from pathlib import Path


def fetch_and_clean(url, out_dir):
    resp = requests.get(url)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # Заголовок страницы
    title = soup.find("h1").get_text().strip()

    # Текстовый контент статьи
    content_div = soup.find("div", {"class": "mw-parser-output"})
    if not content_div:
        return None

    paragraphs = []
    for elem in content_div.find_all(["p", "h2", "h3", "ul", "ol"]):
        text = elem.get_text().strip()
        if text:
            paragraphs.append(text)

    text = "\n\n".join(paragraphs)

    # Сохраняем
    safe_title = title.replace(" ", "_").replace("/", "_")
    out_path = out_dir / f"{safe_title}.md"
    out_path.write_text(f"# {title}\n\n{text}", encoding="utf-8")

    return title, out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urls", required=True, help="Файл со списком URL")
    parser.add_argument("--out", required=True, help="Куда сохранять txt/md")
    parser.add_argument("--delay", type=float, default=2.0, help="Задержка между запросами")
    args = parser.parse_args()

    urls_file = Path(args.urls)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    urls = [u.strip() for u in urls_file.read_text(encoding="utf-8").splitlines() if u.strip()]

    for i, url in enumerate(urls, start=1):
        try:
            title, path = fetch_and_clean(url, out_dir)
            print(f"[{i}/{len(urls)}] Saved: {title} -> {path}")
        except Exception as e:
            print(f"[{i}/{len(urls)}] Error with {url}: {e}")
        time.sleep(args.delay)


if __name__ == "__main__":
    main()
