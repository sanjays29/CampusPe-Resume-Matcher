"""Skill taxonomy used by (a) the synthetic data generator and (b) the skill extractor.

DESIGN CHOICE
-------------
Each category has three skill groups:
  core      - known to the extractor
  adjacent  - known to the extractor
  extra     - NOT known to the extractor. The generator uses them so that some
              job descriptions/resumes contain "unseen" skills. The system must
              handle them through the generic requirement-phrase matcher
              (see feature_extraction.py) instead of the dictionary.
"""

CATEGORIES = {
    "data_science": {
        "core": ["python", "sql", "machine learning", "statistics", "pandas", "numpy", "scikit-learn",
                 "tensorflow", "pytorch", "data visualization", "nlp", "deep learning",
                 "feature engineering", "matplotlib"],
        "adjacent": ["tableau", "power bi", "spark", "excel", "git", "jupyter"],
        "extra": ["mlflow", "airflow", "hugging face", "a/b testing", "bayesian modeling", "xgboost"],
        "titles": ["Data Scientist", "Machine Learning Engineer", "Junior Data Analyst", "AI Engineer"],
        "fields": ["Computer Science", "Statistics", "Mathematics", "Data Science"],
    },
    "web_frontend": {
        "core": ["html", "css", "javascript", "typescript", "react", "redux", "responsive design",
                 "rest api", "webpack", "jest", "tailwind css", "sass"],
        "adjacent": ["git", "figma", "node.js", "accessibility", "next.js", "vue"],
        "extra": ["storybook", "svelte", "web components", "vite", "cypress"],
        "titles": ["Frontend Developer", "React Developer", "UI Engineer", "Web Developer"],
        "fields": ["Computer Science", "Information Technology", "Computer Applications"],
    },
    "backend": {
        "core": ["java", "spring boot", "python", "django", "flask", "node.js", "rest api", "sql",
                 "postgresql", "mongodb", "microservices", "redis", "graphql", "docker"],
        "adjacent": ["git", "kafka", "aws", "linux", "rabbitmq", "ci/cd"],
        "extra": ["grpc", "elasticsearch", "nginx", "hibernate", "celery"],
        "titles": ["Backend Developer", "Software Engineer", "Java Developer", "API Engineer"],
        "fields": ["Computer Science", "Information Technology", "Electronics"],
    },
    "devops_cloud": {
        "core": ["aws", "azure", "docker", "kubernetes", "terraform", "ansible", "jenkins", "ci/cd",
                 "linux", "bash", "monitoring", "prometheus", "grafana", "git"],
        "adjacent": ["python", "networking", "gcp", "sql", "security"],
        "extra": ["helm", "argo cd", "istio", "packer", "vault"],
        "titles": ["DevOps Engineer", "Cloud Engineer", "Site Reliability Engineer", "Platform Engineer"],
        "fields": ["Computer Science", "Information Technology", "Electronics"],
    },
    "mobile": {
        "core": ["android", "kotlin", "java", "swift", "ios", "flutter", "dart", "react native",
                 "firebase", "rest api", "sqlite", "mobile ui design", "git"],
        "adjacent": ["figma", "ci/cd", "push notifications", "unit testing", "agile", "graphql"],
        "extra": ["jetpack compose", "swiftui", "realm", "fastlane", "coroutines"],
        "titles": ["Android Developer", "iOS Developer", "Mobile App Developer", "Flutter Developer"],
        "fields": ["Computer Science", "Information Technology", "Computer Applications"],
    },
    "digital_marketing": {
        "core": ["seo", "sem", "google analytics", "content marketing", "social media marketing",
                 "email marketing", "google ads", "facebook ads", "copywriting", "keyword research",
                 "marketing analytics", "crm"],
        "adjacent": ["canva", "hubspot", "excel", "wordpress", "conversion rate optimization", "agile"],
        "extra": ["semrush", "ahrefs", "mailchimp", "marketo", "influencer outreach"],
        "titles": ["Digital Marketing Executive", "SEO Specialist", "Performance Marketer", "Content Marketer"],
        "fields": ["Marketing", "Business Administration", "Mass Communication"],
    },
    "finance": {
        "core": ["financial reporting", "accounting", "tally", "gst", "taxation", "auditing",
                 "budgeting", "financial analysis", "excel", "accounts payable", "accounts receivable",
                 "reconciliation", "ifrs"],
        "adjacent": ["sap", "quickbooks", "power bi", "sql", "forecasting", "compliance"],
        "extra": ["xbrl", "hyperion", "ind as", "transfer pricing", "treasury management"],
        "titles": ["Accountant", "Financial Analyst", "Audit Associate", "Finance Executive"],
        "fields": ["Commerce", "Accounting", "Finance", "Business Administration"],
    },
    "hr": {
        "core": ["recruitment", "talent acquisition", "onboarding", "payroll", "employee engagement",
                 "performance management", "hris", "labor law", "interviewing",
                 "compensation and benefits", "training and development", "employee relations"],
        "adjacent": ["excel", "ms office", "linkedin recruiter", "workday", "sourcing", "ats"],
        "extra": ["psychometric assessment", "succession planning", "workforce planning",
                  "hr analytics", "darwinbox"],
        "titles": ["HR Executive", "Talent Acquisition Specialist", "HR Generalist", "Recruiter"],
        "fields": ["Human Resources", "Business Administration", "Psychology"],
    },
}

# Categories that are "close" to each other (used for realistic hard negatives).
ADJACENT_CATEGORIES = {
    "data_science": ["backend"], "web_frontend": ["backend", "mobile"],
    "backend": ["data_science", "devops_cloud", "web_frontend"], "devops_cloud": ["backend"],
    "mobile": ["web_frontend", "backend"], "digital_marketing": ["hr"],
    "finance": ["hr"], "hr": ["finance", "digital_marketing"],
}

# Alias -> canonical skill name. Aliases are matched with word boundaries.
ALIASES = {
    "machine learning": ["ml"], "scikit-learn": ["sklearn", "scikit learn"],
    "nlp": ["natural language processing"], "data visualization": ["data visualisation", "data viz"],
    "javascript": ["js", "es6"], "typescript": ["ts"], "react": ["reactjs", "react.js"],
    "node.js": ["nodejs", "node js"], "next.js": ["nextjs"], "vue": ["vue.js", "vuejs"],
    "postgresql": ["postgres"], "mongodb": ["mongo db"], "kubernetes": ["k8s"],
    "aws": ["amazon web services"], "gcp": ["google cloud", "google cloud platform"],
    "azure": ["microsoft azure"], "ci/cd": ["cicd", "ci cd", "continuous integration"],
    "rest api": ["restful api", "rest apis", "restful apis"], "spring boot": ["springboot"],
    "html": ["html5"], "css": ["css3"], "sass": ["scss"], "tailwind css": ["tailwind"],
    "power bi": ["powerbi"], "seo": ["search engine optimization"],
    "sem": ["search engine marketing"], "google analytics": ["ga4"],
    "crm": ["customer relationship management"],
    "hris": ["hr information system"], "ats": ["applicant tracking system", "applicant tracking systems"],
    "gst": ["goods and services tax"], "ifrs": ["international financial reporting standards"],
    "accounts payable": ["a/p"], "accounts receivable": ["a/r"],
    "financial reporting": ["financial statements"], "auditing": ["audit"],
    "talent acquisition": ["talent sourcing"], "recruitment": ["recruiting"],
    "microservices": ["micro services", "microservice"],
    "unit testing": ["unit tests"], "mobile ui design": ["mobile ui"], "monitoring": ["observability"],
    "labor law": ["labour law", "labor laws", "labour laws"],
    "compensation and benefits": ["c&b", "compensation & benefits"],
    "training and development": ["l&d", "learning and development"],
}


def all_known_skills():
    s = set()
    for c in CATEGORIES.values():
        s.update(c["core"])
        s.update(c["adjacent"])
    return sorted(s)


def skill_to_categories():
    m = {}
    for cat, d in CATEGORIES.items():
        for s in d["core"] + d["adjacent"]:
            m.setdefault(s, set()).add(cat)
    return m


# Soft-skill / filler phrases ignored by the unseen-requirement extractor.
SOFT_PHRASES = {
    "communication", "communication skills", "teamwork", "team player", "problem solving",
    "problem-solving", "problem solving skills", "leadership", "attention to detail", "time management",
    "analytical skills", "analytical thinking", "willingness to learn", "good attitude",
    "self-motivated", "fast learner", "interpersonal skills", "strong communication skills",
    "ability to work in a team", "work in a team", "critical thinking", "collaboration",
    "good communication", "strong communication", "team work", "self motivated",
}


# Skills that are *evidence of* (but not identical to) another skill. Used ONLY to show the recruiter a hint such as
# "machine learning not found, but scikit-learn is listed". It never changes the model score.
RELATED = {
    "machine learning": ["scikit-learn", "tensorflow", "pytorch", "deep learning", "nlp", "feature engineering"],
    "deep learning": ["tensorflow", "pytorch", "nlp"], "python": ["pandas", "numpy", "django", "flask", "scikit-learn"],
    "javascript": ["react", "node.js", "typescript", "next.js", "vue"], "java": ["spring boot"],
    "rest api": ["django", "flask", "spring boot", "node.js", "graphql"], "sql": ["postgresql", "sqlite"],
    "data visualization": ["tableau", "power bi", "matplotlib"], "ci/cd": ["jenkins"], "docker": ["kubernetes"],
    "accounting": ["tally", "quickbooks", "sap", "financial reporting"], "recruitment": ["talent acquisition", "sourcing", "interviewing"],
    "talent acquisition": ["recruitment", "sourcing"], "seo": ["keyword research", "google analytics"],
    "android": ["kotlin", "java"], "ios": ["swift"], "html": ["css"], "css": ["sass", "tailwind css"],
}
