"""Map known category-specific memory aliases to stable storage keys.

This application helper retains its demo name; running it directly checks the
alias table locally without a model or database.
"""

MEMORY_KEY_ALIASES = {
    "profile": {
        "full_name": "name",
        "user_name": "name",
        "occupation": "profession",
        "job_title": "profession"
    },
    "preferences": {
        "preferred_language": "programming_language",
        "preferred_programming_language": "programming_language",
        "preferred_database": "database_preference",
        "favorite_database": "database_preference"
    },
    "projects": {
        "project_name": "current_project",
        "active_project": "current_project"
    }
}

def canonicalize_key(
        category: str,
        key: str
) -> str:
    """Resolve a known alias exactly; preserve unknown keys and categories."""
    return MEMORY_KEY_ALIASES.get(category, {}).get(key, key)


if __name__ == "__main__":
    experiments = [
        ("profile", "full_name", "name"),
        ("profile", "occupation", "profession"),
        ("profile", "profession", "profession"),
        ("preferences", "preferred_language", "programming_language"),
        ("preferences", "favorite_database", "database_preference"),
        ("projects", "project_name", "current_project"),
        ("profile", "nationality", "nationality"),
        ("decisions", "atlas_database", "atlas_database"),
        ("projects", "occupation", "occupation"),
    ]
    for category, incoming_key, expected in experiments:
        result = canonicalize_key(category, incoming_key)
        assert result == expected, (
            f"{category}/{incoming_key}: expected {expected}, got {result}"
        )
        print(f"PASS: {category}/{incoming_key} -> {result}")

    print(f"\nAll {len(experiments)} canonicalization experiments passed.")