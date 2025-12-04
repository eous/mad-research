"""
Answer extraction utilities for mathematical verification.

Handles parsing of various formats:
- LaTeX boxed notation: \\boxed{42}
- Fractions: 3/4
- Percentages: 85%
- Scientific notation: 1.5e10
- Plain numbers with commas: 1,234
"""

import re
from typing import Optional


def extract_boxed_content(text: str) -> Optional[str]:
    """
    Extract content from \\boxed{...} with proper handling of nested braces.

    Handles arbitrarily nested braces like:
    - \\boxed{5}
    - \\boxed{\\frac{1}{2}}
    - \\boxed{\\frac{\\sqrt{a^{2}+b^{2}}}{c}}

    Args:
        text: Text containing \\boxed{...}

    Returns:
        Content inside \\boxed{} or None if not found
    """
    # Find start of \boxed{
    match = re.search(r"\\boxed\{", text)
    if not match:
        return None

    start = match.end()  # Position right after \boxed{
    depth = 1
    pos = start

    while pos < len(text) and depth > 0:
        char = text[pos]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        pos += 1

    if depth == 0:
        # Successfully found matching brace
        return text[start : pos - 1]  # Exclude the final }

    return None  # Unmatched braces


def extract_number(text: str) -> Optional[float]:
    """
    Extract numeric value from text.

    Handles:
    - LaTeX boxed: \\boxed{42}
    - Fractions: 3/4, -5/7
    - Percentages: 85%
    - Scientific notation: 1.5e10, 3.2e-5
    - Comma separators: 1,000,000
    - Dollar amounts: $1,234.56
    - Negative numbers: -42

    Args:
        text: Text containing number

    Returns:
        Numeric value or None
    """
    if not text:
        return None

    # Extract from LaTeX boxed notation if present
    boxed_content = extract_boxed_content(text)
    if boxed_content:
        text = boxed_content

    # Clean up text
    text = text.strip()

    # Try patterns in order of specificity
    patterns = [
        # Scientific notation: 1.5e10, -3.2e-5
        (r"(-?\d+\.?\d*[eE][+-]?\d+)", lambda m: float(m.group(1))),
        # Fractions: 3/4, -5/7 (reject zero denominators)
        (r"(-?\d+)/([1-9]\d*)", lambda m: float(m.group(1)) / float(m.group(2))),
        # Percentages: 85% (return as number, not decimal)
        (r"(-?\d+\.?\d*)%", lambda m: float(m.group(1))),
        # Dollar amounts / comma-separated: $1,234.56 or 1,000,000
        (r"\$?(-?[\d,]+\.?\d*)", lambda m: float(m.group(1).replace(",", ""))),
    ]

    for pattern, converter in patterns:
        matches = list(re.finditer(pattern, text))
        if matches:
            try:
                # Use last match (final answer usually at end)
                return converter(matches[-1])
            except (ValueError, ZeroDivisionError):
                continue

    return None


def extract_expression(text: str) -> Optional[str]:
    """
    Extract mathematical expression from text.

    Handles:
    - LaTeX boxed: \\boxed{42}
    - LaTeX fractions: \\frac{3}{4}
    - Equations: x = 5
    - Plain expressions: 2*pi + 1

    Args:
        text: Text containing expression

    Returns:
        Extracted expression string or None
    """
    if not text:
        return None

    # Try LaTeX boxed notation first
    boxed_content = extract_boxed_content(text)
    if boxed_content:
        return boxed_content

    # Try to find equation (x = value)
    eq_match = re.search(r"=\s*([^=\n]+?)(?:\s|$|,|\.)", text)
    if eq_match:
        return eq_match.group(1).strip()

    # Try to find last number/expression
    # Look for mathematical patterns
    math_pattern = r"(?:^|\s)([+-]?(?:\d+\.?\d*|\d*\.?\d+)(?:[eE][+-]?\d+)?(?:/\d+)?(?:\s*[*+\-/^]\s*[\w\d.()]+)*)"
    matches = re.findall(math_pattern, text)
    if matches:
        return matches[-1].strip()  # Return last match

    # Return the whole text as fallback (stripped)
    return text.strip()


def normalize_answer(text: str) -> str:
    """
    Normalize answer text for comparison.

    - Strips whitespace
    - Removes commas from numbers
    - Lowercases
    - Removes trailing periods

    Args:
        text: Answer text

    Returns:
        Normalized text
    """
    if not text:
        return ""

    result = text.strip().lower()

    # Remove commas from numbers
    result = re.sub(r"(\d),(\d)", r"\1\2", result)

    # Remove trailing period if present
    if result.endswith("."):
        result = result[:-1]

    return result
