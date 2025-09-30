import argparse
import json
import re
import csv
from pathlib import Path

# Словарь замен
TERMS_MAP = {
    "AT-AT": "TA-TA",
    "AT-ST": "TS-TA",
    "Альдераан": "Нааредьла",
    "Битва при Явине": "Битва при Енивя",
    "Боба Фетт": "Ттеф Абоб",
    "Дарт Мол": "Лом Трад",
    "Датомир": "Римотад",
    "Дуку": "Укуд",
    "Йода": "Адой",
    "Коррибан": "Набиррок",
    "Корусант": "Тнасурок",
    "Люк Скайуокер": "Рекоуйакс Кюл",
    "Набу": "Убан",
    "Оби-Ван Кеноби": "Ибонек Нав-Ибо",
    "Падме Амидала": "Аладима Емдап",
    "Палпатин": "Нитаплап",
    "Татуин": "Ниутат",
    "Экзегол": "Логезкэ",
    "Энакин Скайуокер": "Рекоуйакс Никанэ",
}


def replace_terms(text: str) -> str:
    for src, tgt in TERMS_MAP.items():
        text = re.sub(rf"\b{re.escape(src)}\b", tgt, text)
    return text


def replace_in_file(file_path: Path, out_dir: Path):
    text = file_path.read_text(encoding="utf-8")

    # Заменяем содержимое
    replaced_text = replace_terms(text)

    # Заменяем название файла
    new_name = file_path.name
    for src, tgt in TERMS_MAP.items():
        if src in new_name:
            new_name = new_name.replace(src, tgt)

    out_path = out_dir / new_name
    out_path.write_text(replaced_text, encoding="utf-8")
    return file_path.name, out_path.name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Папка с исходными файлами (.md)")
    parser.add_argument("--dst", default="knowledge_base", help="Куда сохранять изменённые файлы")
    args = parser.parse_args()

    src_dir = Path(args.src)
    dst_dir = Path(args.dst)
    dst_dir.mkdir(parents=True, exist_ok=True)

    manifest = []

    for file_path in src_dir.glob("*.md"):
        old_name, new_name = replace_in_file(file_path, dst_dir)
        manifest.append((old_name, new_name))
        print(f"Обработан: {old_name} -> {new_name}")

    # Сохраняем словарь замен
    (dst_dir / "terms_map.json").write_text(
        json.dumps(TERMS_MAP, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    # Сохраняем манифест
    with open(dst_dir / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["old_name", "new_name"])
        writer.writerows(manifest)

    print(f"\n✅ Готово! Файлы лежат в {dst_dir}")
    print(f"📄 terms_map.json и manifest.csv тоже сохранены.")


if __name__ == "__main__":
    main()
