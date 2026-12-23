from typing import Tuple, List

try:
    from rich.console import Console

    HAS_RICH = True
except ModuleNotFoundError:
    HAS_RICH = False

from sklearn.feature_extraction.text import CountVectorizer


def highlight_document(doc: str, keywords: List[Tuple[str, float]], vectorizer: CountVectorizer):
    """Highlight keywords in a document.

    Arguments:
        doc: The document for which to extract keywords/keyphrases.
        keywords: The top n keywords for a document with their respective distances
                  to the input document.
        vectorizer: The vectorizer used for tokenizing the document.

    Returns:
        highlighted_text: The document with additional tags to highlight keywords
                          according to the rich package.
    """
    if not HAS_RICH:
        raise ModuleNotFoundError(
            "The `rich` package is required for highlighting which you can install with `pip install rich`."
        )
    keywords_only = [keyword for keyword, _ in keywords]
    max_len = vectorizer.ngram_range[1]

    if max_len == 1:
        highlighted_text = _highlight_one_gram(doc, keywords_only, vectorizer)
    else:
        highlighted_text = _highlight_n_gram(doc, keywords_only, vectorizer)

    from rich.highlighter import RegexHighlighter

    class NullHighlighter(RegexHighlighter):
        """Basic highlighter."""

        base_style = ""
        highlights = [r""]

    console = Console(highlighter=NullHighlighter())
    console.print(highlighted_text)


def _highlight_one_gram(doc: str, keywords: List[str], vectorizer: CountVectorizer) -> str:
    """Highlight 1-gram keywords in a document.

    Arguments:
        doc: The document for which to extract keywords/keyphrases.
        keywords: The top n keywords for a document.
        vectorizer: The vectorizer used for tokenizing the document.

    Returns:
        highlighted_text: The document with additional tags to highlight keywords
                          according to the rich package.
    """
    tokenizer = vectorizer.build_tokenizer()
    tokens = tokenizer(doc)
    separator = "" if "zh" in str(tokenizer) else " "

    highlighted_text = separator.join(
        [f"[black on #FFFF00]{token}[/]" if token.lower() in keywords else f"{token}" for token in tokens]
    ).strip()
    return highlighted_text


def _highlight_n_gram(doc: str, keywords: List[str], vectorizer: CountVectorizer) -> str:
    """Highlight n-gram keywords in a document.

    Arguments:
        doc: The document for which to extract keywords/keyphrases.
        keywords: The top n keywords for a document.
        vectorizer: The vectorizer used for tokenizing the document.

    Returns:
        highlighted_text: The document with additional tags to highlight keywords
                          according to the rich package.
    """
    tokenizer = vectorizer.build_tokenizer()
    tokens = tokenizer(doc)
    max_len = vectorizer.ngram_range[1]
    separator = "" if "zh" in str(tokenizer) else " "

    # Walk the tokens once, highlighting the longest keyword that starts at
    # each position and advancing past exactly the tokens it covers. The
    # previous skip counter advanced by the matched n-gram length while the
    # printed candidate always spanned max_len tokens, which dropped words
    # after a max-length match and duplicated words after a shorter one.
    highlighted_text = []
    index = 0
    while index < len(tokens):
        match = None
        for length in range(min(max_len, len(tokens) - index), 0, -1):
            n_gram = separator.join(tokens[index : index + length])
            if n_gram.lower() in keywords:
                match = (n_gram, length)
                break

        if match:
            highlighted_text.append(f"[black on #FFFF00]{match[0]}[/]")
            index += match[1]
        else:
            highlighted_text.append(tokens[index])
            index += 1

    return separator.join(highlighted_text)
