import random
import time


def process_candidate_keywords(documents, candidate_keywords):
    """Create a common format for candidate keywords."""
    if candidate_keywords is None:
        return [None for _ in documents]
    if not candidate_keywords:
        return [[] for _ in documents]
    if isinstance(candidate_keywords[0], tuple):
        candidate_keywords = [candidate_keywords]

    rows = []
    for row in candidate_keywords:
        if row and isinstance(row[0], tuple):
            row = [keyword for keyword, _ in row]
        rows.append(row)
    return rows


def retry_with_exponential_backoff(
    func,
    initial_delay: float = 1,
    exponential_base: float = 2,
    jitter: bool = True,
    max_retries: int = 10,
    errors: tuple = None,
):
    """Retry a function with exponential backoff."""

    def wrapper(*args, **kwargs):
        # Initialize variables
        num_retries = 0
        delay = initial_delay

        # Loop until a successful response or max_retries is hit or an exception is raised
        while True:
            try:
                return func(*args, **kwargs)

            # Retry on specific errors
            except errors:
                # Increment retries
                num_retries += 1

                # Check if max retries has been reached
                if num_retries > max_retries:
                    raise Exception(f"Maximum number of retries ({max_retries}) exceeded.")

                # Increment the delay
                delay *= exponential_base * (1 + jitter * random.random())

                # Sleep for the delay
                time.sleep(delay)

            # Raise exceptions for any errors not specified
            except Exception as e:
                raise e

    return wrapper
