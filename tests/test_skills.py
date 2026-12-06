import pytest

from app.schemas import JobRequirements, ResumeProfile
from app.skills import guard_bullets, normalize, normalize_all, score_match


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Postgres", "postgresql"),
        ("  K8s ", "kubernetes"),
        ("Large Language Models", "llm"),
        ("Gen AI", "generative ai"),
        ("GitHub Actions", "ci-cd"),
        ("FastAPI.", "fastapi"),
    ],
)
def test_normalize_aliases(raw, expected):
    assert normalize(raw) == expected


def test_normalize_all_dedupes_and_keeps_order():
    assert normalize_all(["Python", "postgres", "PostgreSQL", "", "python"]) == [
        "python",
        "postgresql",
    ]


def test_perfect_match_scores_100():
    resume = ResumeProfile(skills=["Python", "FastAPI", "Docker"], years_experience=5)
    job = JobRequirements(must_have=["python", "fastapi"], nice_to_have=["docker"], min_years=3)

    match = score_match(resume, job)

    assert match.score == 100
    assert match.missing_must_have == []


def test_score_weights_must_have_nice_to_have_and_experience():
    resume = ResumeProfile(skills=["Python", "Docker"], years_experience=2)
    job = JobRequirements(
        must_have=["Python", "FastAPI"],  # 50% covered -> 35 points
        nice_to_have=["Docker", "Azure"],  # 50% covered -> 10 points
        min_years=4,  # 50% fit -> 5 points
    )

    match = score_match(resume, job)

    assert match.score == 50
    assert match.matched == ["python", "docker"]
    assert match.missing_must_have == ["fastapi"]
    assert match.missing_nice_to_have == ["azure"]


def test_aliases_count_as_matches():
    resume = ResumeProfile(skills=["Postgres", "k8s"])
    job = JobRequirements(must_have=["PostgreSQL", "Kubernetes"])

    assert score_match(resume, job).must_have_coverage == 1.0


def test_skill_in_both_lists_only_counts_as_must_have():
    job = JobRequirements(must_have=["Python"], nice_to_have=["python", "Azure"])
    match = score_match(ResumeProfile(skills=["Python"]), job)

    assert match.missing_nice_to_have == ["azure"]
    assert match.nice_to_have_coverage == 0.0


def test_empty_requirements_dont_divide_by_zero():
    assert score_match(ResumeProfile(), JobRequirements()).score == 100


def test_guardrail_rejects_bullets_claiming_missing_skills():
    resume = ResumeProfile(skills=["Python", "FastAPI"])
    job = JobRequirements(must_have=["Python", "Kubernetes"], nice_to_have=["Azure"])
    bullets = [
        "Built FastAPI services in Python",
        "Ran services on K8s clusters",
        "Migrated workloads to Microsoft Azure",
    ]

    kept, rejected = guard_bullets(bullets, resume, job)

    assert kept == ["Built FastAPI services in Python"]
    assert [r.bullet for r in rejected] == bullets[1:]
    assert "kubernetes" in rejected[0].reason
    assert "azure" in rejected[1].reason


def test_guardrail_matches_whole_words_only():
    resume = ResumeProfile(skills=["Python"])
    job = JobRequirements(must_have=["Go"])

    kept, rejected = guard_bullets(["Good at going the extra mile in Python"], resume, job)

    assert rejected == []
    assert len(kept) == 1
