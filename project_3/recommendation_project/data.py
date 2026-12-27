"""Tech stack catalog used for content-based recommendations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TechStack:
    """A technology stack and its descriptive attributes."""

    name: str
    category: str
    description: str
    tags: tuple[str, ...]
    difficulty: str
    ideal_for: str
    learning_path: tuple[str, ...]

    def searchable_text(self) -> str:
        """Combine attributes so TF-IDF can compare the full profile."""
        # Repeat tags so descriptive skills carry more weight than generic prose.
        return " ".join(
            [self.name, self.category, self.description, *self.tags, *self.tags]
        )


TECH_STACKS = (
    TechStack(
        name="Data Science & Machine Learning",
        category="Data and AI",
        description="Build predictive models, analyze data, and deploy machine learning systems.",
        tags=("python", "pandas", "numpy", "scikit-learn", "statistics", "jupyter", "machine learning"),
        difficulty="Intermediate",
        ideal_for="Analytical problem solvers who enjoy data and experimentation.",
        learning_path=("Python", "Statistics", "Machine Learning", "Model Deployment"),
    ),
    TechStack(
        name="Web Development: React & Node.js",
        category="Full-stack web",
        description="Create responsive browser interfaces and scalable JavaScript APIs.",
        tags=("javascript", "typescript", "react", "node.js", "express", "html", "css"),
        difficulty="Beginner-friendly",
        ideal_for="Creative builders who want to ship browser applications.",
        learning_path=("HTML & CSS", "JavaScript", "React", "Node.js"),
    ),
    TechStack(
        name="Mobile Development: Flutter",
        category="Mobile",
        description="Build polished cross-platform mobile apps from a single codebase.",
        tags=("dart", "flutter", "firebase", "mobile", "android", "ios"),
        difficulty="Intermediate",
        ideal_for="Developers who want to build apps for Android and iOS.",
        learning_path=("Dart", "Flutter Widgets", "State Management", "Firebase"),
    ),
    TechStack(
        name="Cloud & DevOps",
        category="Infrastructure",
        description="Automate deployments, manage cloud infrastructure, and monitor services.",
        tags=("docker", "kubernetes", "aws", "linux", "ci/cd", "terraform"),
        difficulty="Advanced",
        ideal_for="System thinkers interested in automation and reliable infrastructure.",
        learning_path=("Linux", "Networking", "Docker", "Kubernetes", "Cloud"),
    ),
    TechStack(
        name="Cybersecurity",
        category="Security",
        description="Protect systems through security testing, network defense, and threat analysis.",
        tags=("networking", "linux", "penetration testing", "ethical hacking", "python"),
        difficulty="Advanced",
        ideal_for="Detail-oriented learners motivated by defensive and offensive security.",
        learning_path=("Networking", "Linux", "Security Fundamentals", "Penetration Testing"),
    ),
    TechStack(
        name="Game Development: Unity",
        category="Games",
        description="Design interactive 2D and 3D games with scripts, physics, and assets.",
        tags=("c#", "unity", "game design", "3d", "physics"),
        difficulty="Intermediate",
        ideal_for="Creative programmers who enjoy interactive design and gameplay.",
        learning_path=("C#", "Unity Basics", "Game Physics", "Publishing"),
    ),
    TechStack(
        name="Backend Development: Python",
        category="Backend",
        description="Build reliable APIs, databases, and business logic with Python.",
        tags=("python", "django", "flask", "sql", "rest api", "postgresql"),
        difficulty="Intermediate",
        ideal_for="Problem solvers who enjoy APIs, databases, and application logic.",
        learning_path=("Python", "SQL", "REST APIs", "Django or Flask"),
    ),
    TechStack(
        name="Business Intelligence",
        category="Analytics",
        description="Turn business data into dashboards, reports, and decision support.",
        tags=("sql", "excel", "power bi", "tableau", "data visualization", "analytics"),
        difficulty="Beginner-friendly",
        ideal_for="Business-minded learners who want to communicate insights with data.",
        learning_path=("Excel", "SQL", "Data Visualization", "Power BI or Tableau"),
    ),
)


def get_tech_stacks() -> tuple[TechStack, ...]:
    """Return the catalog as an immutable tuple."""
    return TECH_STACKS
