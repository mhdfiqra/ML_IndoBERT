def contains_keyword(text: str, keywords: list) -> bool:
    return any(keyword in text for keyword in keywords)
