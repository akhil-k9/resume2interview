import os, json, re, random, math, io
from datetime import datetime, timezone, timedelta

from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import requests

try:
    import PyPDF2
except Exception:
    PyPDF2 = None
try:
    from docx import Document
except Exception:
    Document = None

load_dotenv()
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
IST = timezone(timedelta(hours=5, minutes=30))

def now_ist():
    return datetime.now(IST).replace(tzinfo=None)

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY') or os.urandom(32).hex()
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'instance'), exist_ok=True)
DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'sqlite:///' + os.path.join(BASE_DIR, 'instance', 'resume2interview.db')
).strip()

# Some hosting providers may expose PostgreSQL URLs using the legacy postgres:// scheme.
# SQLAlchemy 2.x expects postgresql://.
if DATABASE_URL.startswith('postgres://'):
    DATABASE_URL = DATABASE_URL.replace('postgres://', 'postgresql://', 1)

app.config['SQLALCHEMY_DATABASE_URI'] = DATABASE_URL
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
app.jinja_env.globals['enumerate'] = enumerate
app.jinja_env.globals['zip'] = zip

GROQ_API_KEY = os.getenv('GROQ_API_KEY', '').strip()
GROQ_MODEL = os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile').strip()
GROQ_BASE = os.getenv('GROQ_BASE_URL', 'https://api.groq.com/openai/v1').strip()
GROQ_TRANSCRIPTION_MODEL = os.getenv('GROQ_TRANSCRIPTION_MODEL', 'whisper-large-v3-turbo').strip()
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}

SKILLS = [
    'python','java','javascript','typescript','c++','c#','react','angular','vue','node.js','nodejs','django','flask','fastapi','spring',
    'html','css','sql','mysql','postgresql','mongodb','redis','docker','kubernetes','git','github','aws','azure','gcp','linux',
    'machine learning','deep learning','tensorflow','pytorch','scikit-learn','pandas','numpy','rest api','graphql','agile','scrum',
    'tableau','data science','nlp','devops','ci/cd','kotlin','swift','flutter','dart','express.js','express','next.js','tailwind','bootstrap',
    'firebase','hadoop','spark','dbms','data structures','oops','object oriented programming','operating systems','cloud computing','api'
]

CATEGORIES = ['Technical','HR','Behavioural','Projects','Certifications']
CATEGORY_COUNTS = {'Technical': 10, 'HR': 5, 'Behavioural': 5, 'Projects': 6, 'Certifications': 4}

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(180), unique=True, nullable=False)
    password = db.Column(db.String(300), nullable=False)
    created_at = db.Column(db.DateTime, default=now_ist)
    sessions = db.relationship('InterviewSession', backref='user', lazy=True, cascade='all,delete-orphan')

class InterviewSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    job_role = db.Column(db.String(200), nullable=False)
    job_desc = db.Column(db.Text, default='')
    resume_filename = db.Column(db.String(300), default='')
    resume_text = db.Column(db.Text, default='')
    profile = db.Column(db.Text, default='{}')
    jd_analysis = db.Column(db.Text, default='{}')
    questions = db.Column(db.Text, default='[]')
    answers = db.Column(db.Text, default='[]')
    evaluations = db.Column(db.Text, default='[]')
    integrity = db.Column(db.Text, default='{}')
    status = db.Column(db.String(40), default='prepared')
    readiness_score = db.Column(db.Float, default=0)
    created_at = db.Column(db.DateTime, default=now_ist)

@login_manager.user_loader
def load_user(uid):
    return db.session.get(User, int(uid))


def allowed_file(name):
    return '.' in name and name.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def read_document(path):
    ext = path.rsplit('.', 1)[-1].lower()
    try:
        if ext == 'txt':
            return open(path, encoding='utf-8', errors='ignore').read()
        if ext == 'pdf' and PyPDF2:
            with open(path, 'rb') as f:
                return '\n'.join((p.extract_text() or '') for p in PyPDF2.PdfReader(f).pages)
        if ext == 'docx' and Document:
            return '\n'.join(p.text for p in Document(path).paragraphs)
    except Exception:
        return ''
    return ''


def normalize_text(text):
    return re.sub(r'\s+', ' ', text or '').strip()


def find_skills(text):
    lower = (text or '').lower()
    found = []
    for skill in SKILLS:
        if re.search(r'(?<![a-z0-9+#.])' + re.escape(skill.lower()) + r'(?![a-z0-9+#.])', lower):
            found.append(skill)
    return list(dict.fromkeys(found))


def _normalize_section_heading(line):
    """Normalize resume headings, including headings embedded in PDF text."""
    value = normalize_text(line).lower()
    value = re.sub(r'^[\s•*\-|]+|[\s:|]+$', '', value)
    value = re.sub(r'\s*&\s*', ' and ', value)
    value = re.sub(r'\s+', ' ', value)
    return value.strip()


def _section_heading_kind(line):
    key = _normalize_section_heading(line)
    if not key or len(key) > 100:
        return None

    exact = {
        'skills':'skills', 'technical skills':'skills', 'technical skill':'skills',
        'core skills':'skills', 'key skills':'skills',
        'skills and technologies':'skills', 'technical expertise':'skills',
        'projects':'projects', 'project':'projects', 'academic projects':'projects',
        'academic project':'projects', 'personal projects':'projects',
        'personal project':'projects', 'project experience':'projects',
        'selected projects':'projects', 'key projects':'projects',
        'project work':'projects',
        'experience':'experience', 'work experience':'experience',
        'professional experience':'experience', 'employment':'experience',
        'employment history':'experience', 'internship':'experience',
        'internships':'experience', 'internship experience':'experience',
        'certifications':'certifications', 'certification':'certifications',
        'certificates':'certifications', 'certifications and licenses':'certifications',
        'licenses and certifications':'certifications',
        'education':'education', 'educational background':'education',
        'academic background':'education', 'academic qualifications':'education',
        'educational qualifications':'education',
        'education and qualifications':'education', 'qualifications':'education',
        'achievements':'achievements', 'achievement':'achievements',
        'awards':'achievements', 'awards and achievements':'achievements',
        'accomplishments':'achievements', 'honors':'achievements'
    }
    if key in exact:
        return exact[key]

    words = set(re.findall(r'[a-z]+', key))
    if words & {'project', 'projects'} and not words & {'experience', 'work', 'employment'}:
        return 'projects'
    if words & {'certification', 'certifications', 'certificate', 'certificates'}:
        return 'certifications'
    if words & {'achievement', 'achievements', 'award', 'awards', 'accomplishment', 'honors'}:
        return 'achievements'
    if words & {'education', 'educational', 'qualification', 'qualifications'}:
        return 'education'
    if 'experience' in words and words & {'work', 'professional', 'employment', 'internship'}:
        return 'experience'
    if words & {'skill', 'skills'}:
        return 'skills'
    return None


def _split_resume_lines(text):
    """Recover logical lines from PDFs whose extractor puts several blocks on one line."""
    raw = (text or '').replace('\r', '\n')
    raw = raw.replace('\u2022', '\n• ')
    # Put common section headings on their own lines even when PDF extraction
    # produced: "EDUCATION B.Tech ... PROJECTS ...".
    headings = (
        r'education(?:al)?(?: background| qualifications)?',
        r'academic background',
        r'academic qualifications',
        r'projects?',
        r'academic projects?',
        r'personal projects?',
        r'selected projects?',
        r'key projects?',
        r'work experience',
        r'professional experience',
        r'experience',
        r'internships?',
        r'certifications?',
        r'certificates',
        r'achievements?',
        r'awards?(?: and achievements)?',
        r'accomplishments?',
        r'skills',
        r'technical skills',
        r'core skills'
    )
    heading_pattern = re.compile(
        r'(?i)(?<![A-Za-z])(' + '|'.join(headings) + r')(?=\s*[:|\\-]|\\s{2,}|$)'
    )
    raw = heading_pattern.sub(lambda m: '\n' + m.group(1) + '\n', raw)
    lines = []
    for line in raw.split('\n'):
        line = normalize_text(line)
        if line:
            lines.append(line)
    return lines


def _section_lines(text):
    """Extract bounded resume sections without mixing unrelated content."""
    lines = _split_resume_lines(text)
    sections = {
        'skills': [], 'projects': [], 'experience': [],
        'certifications': [], 'education': [], 'achievements': []
    }
    current = 'general'

    for line in lines:
        heading = _section_heading_kind(line)
        if heading:
            current = heading
            continue

        # A line may contain a heading plus content after it.
        matched = re.match(
            r'(?i)^(education|academic background|academic qualifications|'
            r'projects?|academic projects?|personal projects?|selected projects?|'
            r'work experience|professional experience|experience|'
            r'certifications?|certificates|achievements?|awards?|accomplishments?|'
            r'technical skills|core skills|skills)\s*[:|\-]\s*(.+)$',
            line
        )
        if matched:
            current = _section_heading_kind(matched.group(1)) or current
            content = normalize_text(matched.group(2))
            if content and current in sections:
                sections[current].append(content)
            continue

        if current in sections:
            sections[current].append(line)

    return lines, sections


def _clean_project_items(values, resume_text, limit=15):
    """Keep project names/short project entries and remove noisy description lines."""
    result = []
    seen = set()
    noise = (
        'technologies used', 'technology used', 'tech stack', 'tools used',
        'responsibilities', 'description', 'role:', 'github', 'http://', 'https://',
        'linkedin', 'source:', 'duration:', 'team size:', 'contribution:'
    )
    for value in values or []:
        value = normalize_text(value).strip('•*- ')
        if not value or len(value) > 220:
            continue
        low = value.lower()
        if any(n in low for n in noise):
            continue
        # Drop obvious bullet sentences that are descriptions rather than titles.
        if len(value.split()) > 28:
            continue
        if low in seen:
            continue
        seen.add(low)
        result.append(value)
    return result[:limit]

def _clean_profile_list(values, resume_text, limit=15, allowed_lines=None):
    """Keep concise evidence that is present in the resume *and* its section.

    When allowed_lines is supplied, an item must be traceable to that specific
    section. This prevents an LLM from moving a project into education merely
    because the same phrase exists somewhere else in the resume.
    """
    source = normalize_text(resume_text).lower()
    allowed_source = normalize_text(' '.join(allowed_lines or [])).lower() if allowed_lines is not None else source
    result = []
    seen = set()
    for value in values or []:
        if not isinstance(value, str):
            continue
        value = normalize_text(value).strip('•*- ')
        if not value or len(value) > 500:
            continue
        lower = value.lower()
        if lower in seen:
            continue
        if lower in source and lower in allowed_source:
            result.append(value)
            seen.add(lower)
    return result[:limit]


def extract_profile(text):
    """Build a dynamic candidate profile from the uploaded resume.

    Section boundaries are deterministic and are the source of truth. Groq may
    help organize evidence, but it cannot move evidence between sections.
    """
    lines, sections = _section_lines(text)
    email = re.search(r'[\w.+-]+@[\w-]+\.[\w.-]+', text or '')
    phone = re.search(r'(?:\+?\d[\d\s().-]{8,}\d)', text or '')

    profile = {
        'name': lines[0][:100] if lines else '',
        'email': email.group(0) if email else '',
        'phone': phone.group(0).strip() if phone else '',
        'skills': find_skills('\n'.join(sections['skills'])) or find_skills(text),
        'projects': _clean_project_items(sections['projects'], text, 15),
        'certifications': sections['certifications'][:12],
        'experience': sections['experience'][:15],
        'education': sections['education'][:12],
        'achievements': sections['achievements'][:12],
        'evidence': lines[:80]
    }

    prompt = f"""Parse the uploaded resume into JSON with keys:
name, skills, projects, certifications, experience, education, achievements.
Do not infer or add facts. For projects, certifications, experience,
education and achievements, copy concise phrases from the resume.
IMPORTANT: keep each item in the same section where it appears in the resume;
do not move projects into education, certifications into projects, etc.
Skills must be technologies/skills explicitly present in the resume.
Return JSON only.

RESUME:
{text[:30000]}"""
    parsed = json_from_llm(call_llm(
        'You are a strict resume parser. Extract only explicit evidence from the supplied resume and preserve section provenance.',
        prompt, 0.05, 1800
    ))
    if isinstance(parsed, dict):
        profile['name'] = normalize_text(parsed.get('name') or profile['name'])[:100]

        # If a section was detected in the PDF, ONLY accept LLM items that are
        # traceable to that exact section. If it was not detected, leave the
        # deterministic field empty rather than risk cross-section contamination.
        section_limits = {
            'projects': 15,
            'certifications': 12,
            'experience': 15,
            'education': 12,
            'achievements': 12,
        }
        for field, limit in section_limits.items():
            # PDF extraction is often multi-column and can glue section headings
            # to unrelated text. Let the LLM organize the section while still
            # requiring every returned phrase to be traceable to the uploaded resume.
            # The previous implementation required a phrase to also occur inside the
            # deterministic section boundary, which caused valid education/projects
            # to disappear when the PDF column order was flattened.
            verified = _clean_profile_list(parsed.get(field), text, limit, allowed_lines=None)
            fallback = [x for x in sections[field] if len(normalize_text(x)) >= 3]
            if verified:
                merged = []
                for item in verified + fallback:
                    item = normalize_text(item).strip('•*- ')
                    if item and item.lower() not in {x.lower() for x in merged}:
                        merged.append(item)
                profile[field] = (_clean_project_items(merged, text, limit) if field == 'projects' else merged[:limit])
            elif not profile.get(field):
                profile[field] = fallback[:limit]

        parsed_skills = [
            normalize_text(x).lower()
            for x in parsed.get('skills', [])
            if isinstance(x, str)
        ]
        parsed_skill_text = ' '.join(parsed_skills)
        controlled_llm_skills = find_skills(parsed_skill_text)
        resume_skills = find_skills(text)
        profile['skills'] = list(dict.fromkeys(
            profile['skills'] + [s for s in controlled_llm_skills if s in resume_skills]
        ))

    return profile


def chunk_text(text, size=850, overlap=120):
    words = normalize_text(text).split()
    if not words:
        return []
    chunks = []
    step = max(1, size - overlap)
    for i in range(0, len(words), step):
        c = ' '.join(words[i:i+size])
        if c:
            chunks.append(c)
    return chunks


def lexical_rag(query, documents, k=4):
    """Small local lexical retriever used to select resume evidence."""
    qtokens = set(re.findall(r'[a-zA-Z0-9+#.]{2,}', (query or '').lower()))
    scored = []
    for doc in documents:
        tokens = set(re.findall(r'[a-zA-Z0-9+#.]{2,}', doc.lower()))
        score = len(qtokens & tokens) / max(1, math.sqrt(len(qtokens) * len(tokens)))
        scored.append((score, doc))
    return [d for s, d in sorted(scored, reverse=True)[:k] if s > 0] or documents[:k]


def call_llm(system, user, temperature=0.2, max_tokens=1800, json_mode=False, retries=2):
    """Call Groq only. Secrets come exclusively from GROQ_API_KEY."""
    if not GROQ_API_KEY:
        return None
    payload = {
        'model': GROQ_MODEL,
        'messages': [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user}
        ],
        'temperature': max(0.0, min(float(temperature), 1.0)),
        'max_tokens': max_tokens
    }
    if json_mode:
        payload['response_format'] = {'type': 'json_object'}

    for attempt in range(retries + 1):
        try:
            r = requests.post(
                GROQ_BASE.rstrip('/') + '/chat/completions',
                headers={
                    'Authorization': f'Bearer {GROQ_API_KEY}',
                    'Content-Type': 'application/json'
                },
                json=payload, timeout=60
            )
            if r.status_code == 429 and attempt < retries:
                import time
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            return data['choices'][0]['message']['content']
        except Exception:
            if attempt >= retries:
                return None
    return None

def json_from_llm(raw):
    if not raw:
        return None
    raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw.strip(), flags=re.I)
    try:
        return json.loads(raw)
    except Exception:
        a, b = raw.find('{'), raw.rfind('}')
        if a >= 0 and b > a:
            try: return json.loads(raw[a:b+1])
            except Exception: pass
        a, b = raw.find('['), raw.rfind(']')
        if a >= 0 and b > a:
            try: return json.loads(raw[a:b+1])
            except Exception: pass
    return None


def transcribe_audio_bytes(audio_bytes, filename='answer.webm', content_type='audio/webm'):
    """Transcribe microphone audio with Groq Whisper. Returns text or None."""
    if not GROQ_API_KEY or not audio_bytes:
        return None
    models = [GROQ_TRANSCRIPTION_MODEL]
    if GROQ_TRANSCRIPTION_MODEL != 'whisper-large-v3':
        models.append('whisper-large-v3')
    for model in models:
        try:
            response = requests.post(
                GROQ_BASE.rstrip('/') + '/audio/transcriptions',
                headers={'Authorization': f'Bearer {GROQ_API_KEY}'},
                files={'file': (filename, io.BytesIO(audio_bytes), content_type)},
                data={'model': model, 'language': 'en', 'response_format': 'json', 'temperature': '0'},
                timeout=90
            )
            response.raise_for_status()
            data = response.json()
            text = normalize_text(data.get('text', '')) if isinstance(data, dict) else ''
            if text:
                return text
        except Exception:
            app.logger.exception('Groq audio transcription failed with model %s', model)
    return None


def analyze_resume_jd(profile, resume_text, job_desc):
    jd_skills = find_skills(job_desc)
    resume_skills = set(profile.get('skills', []))
    missing = [s for s in jd_skills if s not in resume_skills]
    matched = [s for s in jd_skills if s in resume_skills]
    match = round((len(matched)/len(jd_skills))*100, 1) if jd_skills else 70.0
    chunks = chunk_text(resume_text) + chunk_text(job_desc)
    retrieved = lexical_rag(' '.join(jd_skills[:12]) + ' responsibilities requirements', chunks, 5)
    result = {
        'match': match, 'jd_skills': jd_skills, 'matched_skills': matched, 'missing_skills': missing,
        'retrieved_context': retrieved, 'resume_improvements': [
            f'Emphasize verified experience with {matched[0]}.' if matched else 'Emphasize the strongest skills already demonstrated in the resume.',
            'Add measurable project outcomes where the resume already supports them.',
            'Use job-description keywords only when they truthfully describe existing experience.'
        ], 'keyword_gaps': missing[:8]
    }
    prompt = f'''Analyze a candidate resume against a target job description. Never invent candidate experience.
Return JSON with keys: match_score (0-100), strengths (array), missing_skills (array), missing_keywords (array), resume_suggestions (array), priority_skills (array).
RESUME PROFILE: {json.dumps(profile)[:8000]}
JD: {job_desc[:7000]}
RETRIEVED RAG CONTEXT: {json.dumps(retrieved)[:6000]}'''
    raw = call_llm('You are a strict recruitment analyst. Ground every claim in the supplied evidence.', prompt, 0.2, 1800)
    parsed = json_from_llm(raw)
    if isinstance(parsed, dict):
        result.update({
            k: v for k, v in parsed.items()
            if k in {
                'match_score', 'strengths', 'missing_skills',
                'missing_keywords', 'resume_suggestions', 'priority_skills',
                'matched_skills', 'keyword_gaps'
            }
        })
        try:
            result['match'] = float(parsed.get('match_score', result['match']))
        except (TypeError, ValueError):
            pass

    # IMPORTANT: keep a stable schema for every template.
    # Older/partial LLM responses may omit resume_suggestions.
    result.setdefault('resume_suggestions', [])
    result.setdefault('resume_improvements', [])
    result.setdefault('strengths', [])
    result.setdefault('missing_skills', missing)
    result.setdefault('missing_keywords', missing[:8])
    result.setdefault('keyword_gaps', result.get('missing_keywords', [])[:8])
    result.setdefault('matched_skills', matched)
    result.setdefault('priority_skills', missing[:8])

    # The UI calls this field "resume_suggestions".
    # Keep the old internal name as an alias for compatibility.
    if not result['resume_suggestions']:
        result['resume_suggestions'] = list(result.get('resume_improvements', []))
    if not result['resume_improvements']:
        result['resume_improvements'] = list(result['resume_suggestions'])

    # Always give the result page something useful to display.
    if not result['resume_suggestions']:
        result['resume_suggestions'] = [
            'Emphasize verified experience that directly matches the target JD.',
            'Add measurable outcomes to projects or experience where the resume supports them.',
            'Use relevant JD keywords only when they truthfully describe your existing experience.'
        ]
        result['resume_improvements'] = list(result['resume_suggestions'])

    return result


def _available_counts(profile):
    """Adapt the preferred 30-question distribution to available resume evidence."""
    counts = CATEGORY_COUNTS.copy()
    available = []
    if profile.get('skills'): available.append('Technical')
    if profile.get('projects'): available.append('Projects')
    # HR/Behavioural are always possible, but their prompts must use resume evidence.
    available += ['HR', 'Behavioural']
    if profile.get('certifications'): available.append('Certifications')

    for category in ('Projects', 'Certifications'):
        if not profile.get('projects' if category == 'Projects' else 'certifications'):
            counts[category] = 0

    missing = 30 - sum(counts.values())
    recipients = [c for c in ('Technical','Projects','HR','Behavioural')
                  if counts[c] > 0 and c in available]
    if not profile.get('skills'):
        if counts['Technical']:
            counts['Technical'] = 0
            missing += CATEGORY_COUNTS['Technical']
        recipients = [c for c in recipients if c != 'Technical']
    i = 0
    while missing > 0 and recipients:
        counts[recipients[i % len(recipients)]] += 1
        missing -= 1
        i += 1
    return counts


def _resume_evidence(profile):
    return {
        'skills': profile.get('skills', []),
        'projects': profile.get('projects', []),
        'certifications': profile.get('certifications', []),
        'experience': profile.get('experience', []),
        'education': profile.get('education', []),
        'achievements': profile.get('achievements', [])
    }


def _question_supported(q, profile):
    """Reject questions that introduce resume facts not in the profile."""
    if not isinstance(q, dict):
        return False
    category = q.get('type')
    question = normalize_text(q.get('question', ''))
    if not question or category not in CATEGORIES:
        return False

    skills = [s.lower() for s in profile.get('skills', [])]
    projects = [normalize_text(x).lower() for x in profile.get('projects', [])]
    certs = [normalize_text(x).lower() for x in profile.get('certifications', [])]
    experience = [normalize_text(x).lower() for x in profile.get('experience', [])]
    ql = question.lower()

    # Detect known technology names in the question and require resume support.
    mentioned_known = [s for s in SKILLS if re.search(
        r'(?<![a-z0-9+#.])' + re.escape(s.lower()) + r'(?![a-z0-9+#.])', ql)]
    if mentioned_known and any(s not in skills for s in mentioned_known):
        return False

    if category == 'Projects' and projects:
        # At least one explicit project phrase/name must appear.
        if not any(p and p in ql for p in projects):
            # Also accept a distinctive first line token if exact full line is too long.
            project_tokens = []
            for p in projects:
                project_tokens.extend(re.findall(r'[a-zA-Z][a-zA-Z0-9_-]{3,}', p)[:4])
            if not any(t.lower() in ql for t in project_tokens):
                return False
    if category == 'Certifications' and certs:
        if not any(c in ql for c in certs):
            cert_tokens = []
            for c in certs:
                cert_tokens.extend(re.findall(r'[a-zA-Z][a-zA-Z0-9_-]{3,}', c)[:5])
            if not any(t.lower() in ql for t in cert_tokens):
                return False

    # Explicit experience/company facts must be traceable to experience evidence.
    known_companies = []
    for item in experience:
        known_companies += re.findall(r'\b[A-Z][A-Za-z0-9&.-]{2,}\b', item)
    for token in known_companies:
        if token.lower() in ql and token.lower() not in ql:
            return False

    # Prevent unsupported "my experience" claims when there is no experience.
    if category in ('HR', 'Behavioural') and not (profile.get('projects') or profile.get('experience') or profile.get('education') or profile.get('achievements')):
        # Only resume-independent self-reflection is safe when the resume has no evidence.
        allowed = ('skills', 'resume', 'learning', 'technology', 'role', 'strength', 'improve')
        if not any(w in ql for w in allowed):
            return False
    return True


def _dedupe_questions(items, profile, counts):
    final, seen = [], set()
    current = {c: 0 for c in CATEGORIES}
    for q in items or []:
        q = dict(q) if isinstance(q, dict) else {}
        q['question'] = normalize_text(q.get('question', ''))
        qtype = q.get('type')
        if current.get(qtype, 0) >= counts.get(qtype, 0):
            continue
        key = q['question'].lower()
        if not key or key in seen or not _question_supported(q, profile):
            continue
        seen.add(key)
        q.setdefault('difficulty', 'Intermediate')
        q.setdefault('skill', '')
        q['reason'] = 'Grounded in the uploaded resume evidence.'
        current[qtype] += 1
        final.append(q)
    return final, current, seen


def local_question_bank(profile, jd):
    """Dynamic offline question generation. It never contains candidate facts."""
    counts = _available_counts(profile)
    bank = []
    skills = profile.get('skills', [])
    projects = profile.get('projects', [])
    certs = profile.get('certifications', [])
    exp = profile.get('experience', [])
    education = profile.get('education', [])
    achievements = profile.get('achievements', [])

    variants = [
        'Focus on the decision you made.',
        'Focus on how you would verify the result.',
        'Focus on one limitation you noticed.',
        'Focus on how you would explain it to an interviewer.',
        'Focus on what you learned from the work.',
        'Focus on a practical trade-off.',
        'Focus on how you would improve the approach.',
        'Focus on how the evidence in your resume supports your explanation.',
        'Focus on one implementation detail you can defend.',
        'Focus on what you would do differently next time.',
        'Focus on the reasoning behind your approach.',
        'Focus on how you tested or validated the work.',
        'Focus on reliability and maintainability.',
        'Focus on what you can demonstrate confidently.',
        'Focus on a concrete example from the supplied resume.'
    ]
    technical_templates = [
        'How did you use {s} in the resume evidence you provided, and what design decision did you make?',
        'What practical problem did you solve using {s}, based on your resume?',
        'How would you test or validate the {s} work described on your resume?',
        'What trade-off did you consider when using {s} in your documented work?',
        'How would you troubleshoot a failure in the {s} work you describe on your resume?',
        'What part of your {s} work would you improve for a production setting?',
        'How does {s} interact with another technology explicitly listed on your resume?',
        'Explain one important concept of {s} that you can connect to your resume evidence.',
        'What implementation decision did you make while working with {s}?',
        'What did you learn from the {s} work shown on your resume?'
    ]
    for i in range(counts['Technical']):
        if skills:
            s = skills[i % len(skills)]
            q = technical_templates[i % len(technical_templates)].format(s=s)
            if i >= len(technical_templates):
                q += ' ' + variants[(i - len(technical_templates)) % len(variants)]
            bank.append({'type':'Technical','question':q,
                         'difficulty':'Intermediate','skill':s})
    project_templates = [
        'Walk me through {p}. What problem did it address and what does your resume show about your contribution?',
        'What technical challenge can you discuss from {p}, based on the evidence in your resume?',
        'Which technologies listed with {p} did you use, and why were they appropriate?',
        'How did you test, validate, or demonstrate {p} according to your resume?',
        'What would you improve in {p} without changing the facts documented on your resume?',
        'What did you learn from building or contributing to {p}?'
    ]
    for i in range(counts['Projects']):
        if projects:
            p = projects[i % len(projects)]
            q = project_templates[i % 6].format(p=p)
            if i >= 6:
                q += ' ' + variants[(i - 6) % len(variants)]
            bank.append({'type':'Projects','question':q,
                         'difficulty':'Intermediate','skill':''})
    cert_templates = [
        'What did you learn from {c} that you can explain confidently?',
        'How could you apply knowledge from {c} to a practical task?',
        'Which concept associated with {c} would you like to strengthen further?',
        'How has completing {c} influenced the way you approach technical learning?'
    ]
    for i in range(counts['Certifications']):
        if certs:
            c = certs[i % len(certs)]
            q = cert_templates[i % 4].format(c=c)
            if i >= 4:
                q += ' ' + variants[(i - 4) % len(variants)]
            bank.append({'type':'Certifications','question':q,
                         'difficulty':'Intermediate','skill':''})

    evidence_anchor = projects[0] if projects else (exp[0] if exp else (education[0] if education else 'the evidence in your resume'))
    hr_templates = [
        f'Tell me about yourself using the strongest evidence shown in your resume, especially {evidence_anchor}.',
        'Which part of your resume best demonstrates that you are ready for this role, and why?',
        'What is one skill or area shown on your resume that you want to strengthen next?',
        'How do the projects, education, skills, or achievements on your resume reflect your learning approach?',
        'Which item on your resume would you most like an interviewer to ask about, and why?'
    ]
    for i in range(counts['HR']):
        q = hr_templates[i % len(hr_templates)]
        if i >= len(hr_templates):
            q += ' ' + variants[(i - len(hr_templates)) % len(variants)]
        bank.append({'type':'HR','question':q,
                     'difficulty':'Intermediate','skill':''})

    beh_templates = [
        f'Describe a challenge you can support with evidence from {evidence_anchor}, and explain how you approached it.',
        'Tell me about a time you had to learn something reflected in your resume. What was your approach?',
        'Describe a problem from your documented project, education, internship, or achievement work and how you handled it.',
        'Tell me about a piece of resume evidence that shows how you respond when something does not work as expected.',
        'What did you learn from one experience or project explicitly documented on your resume?'
    ]
    for i in range(counts['Behavioural']):
        q = beh_templates[i % len(beh_templates)]
        if i >= len(beh_templates):
            q += ' ' + variants[(i - len(beh_templates)) % len(variants)]
        bank.append({'type':'Behavioural','question':q,
                     'difficulty':'Intermediate','skill':''})
    return bank


def generate_questions(profile, jd):
    counts = _available_counts(profile)
    evidence = _resume_evidence(profile)
    chunks = chunk_text(json.dumps(evidence, ensure_ascii=False)) + chunk_text(jd)
    prompt = f"""Generate interview questions using ONLY the candidate resume evidence below.
Preferred categories are Technical 10, Projects 6, HR 5, Behavioural 5, Certifications 4,
but the requested counts below have already been adapted to what actually exists in the resume:
{json.dumps(counts)}

Do not invent skills, projects, certifications, employers, responsibilities, achievements,
metrics or technologies. Technical questions must reference a skill explicitly present.
Project questions must reference an explicit project/evidence item. Certification questions
must reference an explicit certification. HR and Behavioural questions must be answerable from
resume evidence or honest self-reflection without assuming an experience not shown.
Return a JSON object with key "questions" containing an array. Each item must have:
type, question, difficulty, skill, reason.

RESUME EVIDENCE:
{json.dumps(evidence, ensure_ascii=False)[:12000]}

RETRIEVED EVIDENCE:
{json.dumps(lexical_rag('skills projects certifications experience education achievements', chunks, 8), ensure_ascii=False)[:9000]}

TARGET JOB DESCRIPTION:
{jd[:6000]}"""
    parsed = json_from_llm(call_llm(
        'You are a strict adaptive interviewer. Return JSON only and never fabricate resume facts.',
        prompt, 0.15, 5000, json_mode=True
    ))
    llm_items = parsed.get('questions', []) if isinstance(parsed, dict) else []
    final, current, seen = _dedupe_questions(llm_items, profile, counts)

    # Deterministic fallback fills any missing category without candidate-specific data.
    fallback, _, _ = _dedupe_questions(local_question_bank(profile, jd), profile, counts)
    for q in fallback:
        if len(final) >= 30:
            break
        typ = q['type']
        if current[typ] < counts[typ] and q['question'].lower() not in seen:
            final.append(q); current[typ] += 1; seen.add(q['question'].lower())

    # If a generated batch still lacks questions, use more dynamic templates based
    # on the available evidence; never pad with invented candidate facts.
    if len(final) < 30:
        extra = local_question_bank(profile, jd)
        for q in extra:
            if len(final) >= 30: break
            key = q['question'].lower()
            if key not in seen and current.get(q['type'], 0) < counts.get(q['type'], 0):
                final.append(q); current[q['type']] += 1; seen.add(key)

    random.shuffle(final)
    for q in final:
        q['suggested_answer'] = ''
        q['suggested_answer_available'] = True
    return final[:30]


def _answer_prompt(question, profile, jd):
    qtype = question.get('type', 'Interview')
    relevant = _resume_evidence(profile)
    # Retrieve only evidence lexically related to the exact current question.
    docs = []
    for field in ('skills','projects','certifications','experience','education','achievements'):
        docs += [str(x) for x in relevant.get(field, [])]
    retrieved = lexical_rag(question.get('question', ''), docs, 6)
    return f"""Write a suggested interview answer for the EXACT current question.
Use ONLY the supplied resume evidence. Never invent a result, metric, employer,
technology, responsibility, project detail, certification or achievement.
If a detail is missing, say so naturally and answer using only what can be supported.
For HR/Behavioural use a concise STAR-like structure when the evidence supports it.
For technical/project questions, directly address the exact question and reference the
relevant resume evidence. Sound like a natural student/fresher, not a generic template.
Return only the answer text, about 70-130 words.

QUESTION CATEGORY: {qtype}
EXACT QUESTION: {question.get('question','')}
QUESTION SKILL: {question.get('skill','')}

RESUME PROFILE:
{json.dumps(relevant, ensure_ascii=False)[:12000]}

MOST RELEVANT RESUME EVIDENCE:
{json.dumps(retrieved, ensure_ascii=False)[:6000]}

TARGET JOB:
{jd[:4000]}"""


def _safe_fallback_answer(question, profile):
    q = question.get('question', '')
    qtype = question.get('type', 'Interview')
    skills = profile.get('skills', [])
    projects = profile.get('projects', [])
    certs = profile.get('certifications', [])
    exp = profile.get('experience', [])
    edu = profile.get('education', [])
    anchor = projects[0] if projects else (exp[0] if exp else (edu[0] if edu else 'the experience documented on my resume'))
    if qtype == 'Technical' and skills:
        return (f"For this question, I would explain how {question.get('skill') or skills[0]} is represented in my resume "
                f"and focus on the practical work I can demonstrate. I would describe the approach I used, why I chose it, "
                f"how I tested it, and what I learned. I would avoid claiming a detail that is not documented and be clear "
                f"about what I know versus what I would need to learn.")
    if qtype == 'Projects' and projects:
        selected = next((p for p in projects if any(
            token.lower() in q.lower() for token in re.findall(r'[a-zA-Z][a-zA-Z0-9_-]{3,}', normalize_text(p))[:6]
        )), projects[0])
        return (f"I would start with {selected}, which is explicitly listed on my resume. I would explain the problem it addressed, "
                f"the contribution and technologies that are actually documented, and then discuss a challenge I can support "
                f"with evidence. I would finish with what I learned and what I would improve next, without inventing metrics "
                f"or functionality that is not on my resume.")
    if qtype == 'Certifications' and certs:
        selected = next((c for c in certs if any(
            token.lower() in q.lower() for token in re.findall(r'[a-zA-Z][a-zA-Z0-9_-]{3,}', normalize_text(c))[:6]
        )), certs[0])
        return (f"I would focus on {selected} and explain the concepts I can genuinely demonstrate from that certification. "
                f"If the question asks about practical application, I would connect it only to work that appears on my resume. "
                f"Where I have not yet applied a concept in a real project, I would say that honestly and explain how I would "
                f"approach applying it.")
    return (f"I would answer this by connecting it to the evidence on my resume, especially {anchor}. "
            f"I would explain the situation or context, the specific action I can genuinely support, and what I learned. "
            f"If the resume does not contain a specific result or metric, I would not invent one; I would describe the outcome "
            f"at the level supported by the evidence.")

def _question_terms(question):
    return set(re.findall(r'[a-zA-Z0-9+#.]{3,}', normalize_text(question).lower()))


def _answer_similarity(a, b):
    """Token Jaccard similarity used to reject near-duplicate suggestions."""
    ta = set(re.findall(r'[a-zA-Z0-9+#.]{3,}', normalize_text(a).lower()))
    tb = set(re.findall(r'[a-zA-Z0-9+#.]{3,}', normalize_text(b).lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def _answer_matches_question(question, answer, profile, existing_answers=None):
    answer = normalize_text(answer)
    if len(answer) < 45:
        return False
    lower = answer.lower()
    ql = normalize_text(question.get('question', '')).lower()
    supported_skills = {normalize_text(s).lower() for s in profile.get('skills', [])}

    # Never allow a generated answer to introduce a known technology absent from the resume.
    for skill in SKILLS:
        if re.search(r'(?<![a-z0-9+#.])' + re.escape(skill.lower()) + r'(?![a-z0-9+#.])', lower):
            if skill.lower() not in supported_skills:
                return False

    qtype = question.get('type')
    if qtype == 'Technical' and question.get('skill'):
        skill = normalize_text(question['skill']).lower()
        if skill not in lower:
            return False
    elif qtype == 'Projects' and profile.get('projects'):
        matched = False
        for project in profile['projects']:
            tokens = re.findall(r'[a-zA-Z][a-zA-Z0-9_-]{3,}', normalize_text(project))[:8]
            if any(token.lower() in ql and token.lower() in lower for token in tokens):
                matched = True
                break
        if not matched:
            return False
    elif qtype == 'Certifications' and profile.get('certifications'):
        matched = False
        for cert in profile['certifications']:
            tokens = re.findall(r'[a-zA-Z][a-zA-Z0-9_-]{3,}', normalize_text(cert))[:8]
            if any(token.lower() in ql and token.lower() in lower for token in tokens):
                matched = True
                break
        if not matched:
            return False

    # The answer must share meaningful language with the exact question/evidence.
    qterms = {t for t in _question_terms(ql) if t not in {'what','which','how','why','your','tell','about','from','the','and','you','did','would','can','could'}}
    aterms = set(re.findall(r'[a-zA-Z0-9+#.]{3,}', lower))
    evidence_terms = set()
    for field in ('skills','projects','certifications','experience','education','achievements'):
        for item in profile.get(field, []) if isinstance(profile.get(field, []), list) else []:
            evidence_terms |= set(re.findall(r'[a-zA-Z0-9+#.]{3,}', normalize_text(item).lower()))
    if qterms and not ((qterms & aterms) or (evidence_terms & aterms)):
        return False

    for old in existing_answers or []:
        if _answer_similarity(answer, old) >= 0.62:
            return False
    return True


def _answer_prompt(question, profile, jd, variation_hint=''):
    qtype = question.get('type', 'Interview')
    relevant = _resume_evidence(profile)
    docs = []
    for field in ('skills','projects','certifications','experience','education','achievements'):
        docs += [str(x) for x in relevant.get(field, [])]
    retrieved = lexical_rag(question.get('question', ''), docs, 7)
    return f"""Write a suggested interview answer for the EXACT current question.\n\nHARD RULES:\n- Use ONLY supplied resume evidence. Never invent a result, metric, employer, technology, responsibility, project detail, certification, achievement, or event.\n- Answer THIS question directly; do not give a generic interview introduction.\n- Mention the specific resume entity named or implied by the question whenever the evidence supports it.\n- If the resume does not contain enough detail for a requested fact, explicitly say that the resume does not specify that detail and then explain only what is supported.\n- Do not reuse stock phrases or another question's answer. Start from the question's actual subject.\n- For technical questions: explain the practical use/decision/validation of the named skill, not a textbook definition unless the question asks for one.\n- For project questions: focus on the named project and only its documented evidence.\n- For certification questions: focus on the named certification and supported learning/application.\n- For HR/Behavioural: use a concise STAR-like structure only when the resume contains enough evidence; otherwise be honest about what is and is not documented.\n- Sound like a natural student/fresher.\n- Return ONLY the answer text, about 80-140 words.\n\nQUESTION CATEGORY: {qtype}\nEXACT QUESTION: {question.get('question','')}\nQUESTION SKILL: {question.get('skill','')}\nVARIATION REQUIREMENT: {variation_hint}\n\nRESUME PROFILE:\n{json.dumps(relevant, ensure_ascii=False)[:14000]}\n\nMOST RELEVANT RESUME EVIDENCE:\n{json.dumps(retrieved, ensure_ascii=False)[:7000]}\n\nTARGET JOB:\n{jd[:4000]}"""


def _safe_fallback_answer(question, profile, variation_index=0):
    """Deterministic, candidate-specific fallback; every question gets different evidence/angle."""
    q = normalize_text(question.get('question', ''))
    qtype = question.get('type', 'Interview')
    skills = profile.get('skills', []) if isinstance(profile.get('skills', []), list) else []
    projects = profile.get('projects', []) if isinstance(profile.get('projects', []), list) else []
    certs = profile.get('certifications', []) if isinstance(profile.get('certifications', []), list) else []
    exp = profile.get('experience', []) if isinstance(profile.get('experience', []), list) else []
    edu = profile.get('education', []) if isinstance(profile.get('education', []), list) else []
    achievements = profile.get('achievements', []) if isinstance(profile.get('achievements', []), list) else []
    evidence = projects + exp + certs + achievements + edu
    if not evidence:
        evidence = ['the information documented in my uploaded resume']
    anchor = evidence[variation_index % len(evidence)]

    if qtype == 'Technical' and skills:
        skill = question.get('skill') or skills[variation_index % len(skills)]
        angles = [
            f'practical use of {skill}', f'design reasoning around {skill}',
            f'testing or validation of {skill}', f'a limitation of the {skill} work',
            f'how the {skill} work could be improved'
        ]
        angle = angles[variation_index % len(angles)]
        return (f"For this question, I would focus on {angle} as it appears in my resume. "
                f"I would explain the part of the work I can directly support from my resume, the approach I took, "
                f"and the reasoning behind it. I would avoid adding a tool, metric, or responsibility that is not documented. "
                f"If the interviewer asks for a detail that my resume does not specify, I would be transparent about that "
                f"and then explain what I understand and how I would verify or improve the approach.")
    if qtype == 'Projects' and projects:
        project = next((p for p in projects if any(t.lower() in q.lower() for t in re.findall(r'[a-zA-Z][a-zA-Z0-9_-]{3,}', normalize_text(p))[:8])), projects[variation_index % len(projects)])
        angles = ['the problem and purpose', 'my documented contribution', 'the technologies explicitly associated with it', 'testing or validation', 'a challenge supported by the resume', 'what I learned from it']
        return (f"I would answer this by focusing on {project} and the {angles[variation_index % len(angles)]}. "
                f"I would first explain only the project details that are stated in my resume, then connect those details "
                f"to the exact point in the question. I would distinguish clearly between what I actually documented and "
                f"what I would investigate further rather than inventing a result or implementation detail. This keeps my answer "
                f"specific to the project while remaining accurate to my resume.")
    if qtype == 'Certifications' and certs:
        cert = next((c for c in certs if any(t.lower() in q.lower() for t in re.findall(r'[a-zA-Z][a-zA-Z0-9_-]{3,}', normalize_text(c))[:8])), certs[variation_index % len(certs)])
        angles = ['the main learning', 'practical application', 'a concept I want to strengthen', 'how it changed my learning approach']
        return (f"I would connect this question to {cert}, which is listed in my resume. I would focus on {angles[variation_index % len(angles)]} "
                f"and explain the knowledge I can genuinely support. If the question asks about a real-world application that is not "
                f"documented in my resume, I would say that directly instead of claiming an experience I do not have. "
                f"I would then explain how I would apply or strengthen the relevant knowledge in a practical setting.")
    return (f"I would answer this by connecting it to {anchor}, because that is evidence actually present in my resume. "
            f"The key point I would address is the specific question: {q}. I would explain the context and the part I can "
            f"personally support from my documented experience, then describe what I learned or would improve where the resume "
            f"supports that statement. I would not add a company, technology, responsibility, metric, or achievement that is not listed.")


def generate_suggested_answer(question, profile, jd, existing_answers=None, variation_index=0):
    hints = [
        'Use the named resume entity first and focus on practical details.',
        'Emphasize the decision/reasoning behind the documented work.',
        'Emphasize validation/testing or how the work was checked.',
        'Emphasize a supported limitation, challenge, or trade-off.',
        'Emphasize learning and a realistic improvement, without inventing outcomes.'
    ]
    for attempt in range(3):
        raw = call_llm(
            'You are a precise interview coach. The exact question is authoritative. Never fabricate resume facts. Every answer must be materially different from the supplied existing answers.',
            _answer_prompt(question, profile, jd, hints[(variation_index + attempt) % len(hints)]),
            0.25 if attempt else 0.18, 1000, False, 1
        )
        if raw:
            cleaned = re.sub(r'^```(?:text|json)?\s*|\s*```$', '', raw.strip(), flags=re.I)
            if _answer_matches_question(question, cleaned, profile, existing_answers):
                return cleaned
    return _safe_fallback_answer(question, profile, variation_index)


def generate_suggested_answers_batch(questions, profile, jd):
    """Generate answers one question at a time so one generic batch response cannot contaminate all 30 answers."""
    answers = []
    for i, q in enumerate(questions):
        answer = generate_suggested_answer(q, profile, jd, existing_answers=answers, variation_index=i)
        # A final deterministic uniqueness guard, including fallback answers.
        if any(_answer_similarity(answer, old) >= 0.62 for old in answers):
            answer = _safe_fallback_answer(q, profile, i + len(answers))
        if any(_answer_similarity(answer, old) >= 0.62 for old in answers):
            # Add a question-specific closing based on the exact question terms.
            anchor_terms = [t for t in _question_terms(q.get('question','')) if len(t) > 4][:4]
            answer = normalize_text(answer) + ' I would keep the explanation focused on ' + ', '.join(anchor_terms or ['the exact point asked']) + '.'
        answers.append(answer)
    return answers


def evaluate_answer(q, answer, profile, jd):
    answer=normalize_text(answer); words=re.findall(r'\b\w+\b',answer); length=len(words)
    qterms=set(re.findall(r'[a-zA-Z0-9+#.]{3,}',q.get('question','').lower())); aterms=set(w.lower() for w in words)
    overlap=len(qterms & aterms); specificity=min(10,4+overlap*0.7+(2 if length>=60 else 0))
    completeness=min(10,2.5+length/20); clarity=9 if length>=70 else 8 if length>=40 else 6 if length>=20 else 3
    relevance=min(10,4+overlap*0.8+(1 if any(s.lower() in answer.lower() for s in profile.get('skills',[])) else 0))
    overall=round((specificity+completeness+clarity+relevance)/4,1)
    llm = call_llm('Evaluate the answer only against the question and supplied evidence. Do not invent facts. Return JSON with overall, relevance, correctness, completeness, clarity, feedback, missing_points.',
                   f'QUESTION: {q.get("question")}\nANSWER: {answer}\nRESUME PROFILE: {json.dumps(profile)[:5000]}\nJD: {jd[:4000]}',0.15,900)
    parsed=json_from_llm(llm)
    if isinstance(parsed,dict):
        for k in ['overall','relevance','correctness','completeness','clarity']:
            if k in parsed:
                try: parsed[k]=float(parsed[k])
                except: pass
        parsed.setdefault('feedback','Good effort. Add concrete evidence and outcomes.'); parsed.setdefault('missing_points','Add one specific example, reasoning and measurable result where available.'); return parsed
    return {'overall':overall,'relevance':round(relevance,1),'correctness':round(specificity,1),'completeness':round(completeness,1),'clarity':round(clarity,1),
            'feedback':'Strong structure.' if overall>=8 else 'Good start. Add concrete evidence, reasoning and outcomes.' if overall>=6 else 'Needs more depth. Explain your action and result.',
            'missing_points':'Add a concrete example, technical reasoning and result.' if overall<8 else 'Consider a deeper trade-off or measurable outcome.'}


def adaptive_next(questions, answers, evaluations, skipped):
    used={a.get('index') for a in answers} | set(skipped)
    candidates=[(i,q) for i,q in enumerate(questions) if i not in used]
    if not candidates: return len(questions)
    if not evaluations: return random.choice(candidates)[0]
    last=float(evaluations[-1].get('overall',0)); prev=answers[-1].get('index') if answers else None
    prevq=questions[prev] if prev is not None and prev < len(questions) else {}
    if last>=8:
        related=[x for x in candidates if x[1].get('skill') and x[1].get('skill')==prevq.get('skill')]
        if related: return random.choice(related)[0]
    if last<5.5:
        easier=[x for x in candidates if x[1].get('type') in ('Technical','Projects') and x[1].get('difficulty') in ('Beginner','Easy','Intermediate')]
        if easier: return random.choice(easier)[0]
    return random.choice(candidates)[0]


def compute_analytics(questions, answers, evaluations):
    answered_by={a.get('index'):a for a in answers}; eval_by={a.get('index'):e for a,e in zip(answers,evaluations)}
    cats={c:[] for c in CATEGORIES}
    for idx,e in eval_by.items():
        if idx is not None and idx < len(questions): cats.setdefault(questions[idx].get('type','Other'),[]).append(float(e.get('overall',0))*10)
    cat_scores={c:round(sum(v)/len(v),1) if v else 0 for c,v in cats.items()}
    overall=round(sum(e.get('overall',0) for e in evaluations)/len(evaluations)*10,1) if evaluations else 0
    return overall,cat_scores


def skill_gaps(s, evaluations):
    profile=json.loads(s.profile); jd=json.loads(s.jd_analysis or '{}'); resume=set(profile.get('skills',[])); required=jd.get('jd_skills',[])
    # interview evidence per skill
    skill_scores={}
    questions=json.loads(s.questions); answers=json.loads(s.answers)
    for a,e in zip(answers,evaluations):
        q=questions[a.get('index',0)] if a.get('index',0)<len(questions) else {}
        if q.get('skill'): skill_scores[q['skill']]=max(skill_scores.get(q['skill'],0),float(e.get('overall',0))*10)
    rows=[]
    for skill in required:
        if skill not in resume: status='Missing'; score=0
        elif skill_scores.get(skill,100)>=80: status='Strong'; score=skill_scores.get(skill,100)
        elif skill_scores.get(skill,0)>=60: status='Moderate'; score=skill_scores.get(skill,60)
        else: status='Needs Improvement'; score=skill_scores.get(skill,45)
        priority='High' if skill not in resume else ('Medium' if score<75 else 'Low')
        rows.append({'skill':skill,'status':status,'score':round(score,1),'priority':priority,'why':f'{skill} is relevant to the target JD.'})
    for skill in sorted(set(profile.get('skills',[])) - set(required)):
        if skill_scores.get(skill,100)<60:
            rows.append({'skill':skill,'status':'Needs Improvement','score':skill_scores.get(skill,50),'priority':'Medium','why':'Interview evidence suggests additional practice would help.'})
    return sorted(rows,key=lambda x:({'High':0,'Medium':1,'Low':2}[x['priority']],x['score']))


def owned(sid):
    s=db.session.get(InterviewSession,sid)
    return s if s and s.user_id==current_user.id else None

@app.errorhandler(413)
def payload_too_large(_):
    flash('The uploaded file is too large. Please use a resume smaller than 8 MB.', 'error')
    return redirect(url_for('prepare')) if current_user.is_authenticated else redirect(url_for('index'))


@app.errorhandler(500)
def internal_error(_):
    db.session.rollback()
    flash('Something went wrong on the server. Please try again.', 'error')
    return redirect(url_for('dashboard')) if current_user.is_authenticated else redirect(url_for('index'))


@app.context_processor
def globals_ctx(): return {'year':datetime.now().year}

@app.route('/')
def index(): return render_template('index.html')

@app.route('/register',methods=['GET','POST'])
def register():
    if current_user.is_authenticated:return redirect(url_for('dashboard'))
    if request.method=='POST':
        name=request.form.get('name','').strip(); email=request.form.get('email','').strip().lower(); pwd=request.form.get('password','')
        if not name or not email or len(pwd)<6: flash('Enter valid details. Password must be at least 6 characters.','error')
        elif User.query.filter_by(email=email).first(): flash('Email already exists.','error')
        else:
            db.session.add(User(name=name,email=email,password=generate_password_hash(pwd)));db.session.commit();flash('Account created. Please login.','success');return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login',methods=['GET','POST'])
def login():
    if current_user.is_authenticated:return redirect(url_for('dashboard'))
    if request.method=='POST':
        u=User.query.filter_by(email=request.form.get('email','').strip().lower()).first()
        if u and check_password_hash(u.password,request.form.get('password','')):login_user(u);return redirect(url_for('dashboard'))
        flash('Invalid email or password.','error')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():logout_user();return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    sessions=InterviewSession.query.filter_by(user_id=current_user.id).order_by(InterviewSession.created_at.desc()).limit(8).all()
    scores=[s.readiness_score for s in InterviewSession.query.filter_by(user_id=current_user.id).all() if s.readiness_score]
    latest = sessions[0] if sessions else None
    return render_template('dashboard.html', sessions=sessions, total=len(scores), avg=round(sum(scores)/len(scores),1) if scores else 0, latest=latest)

@app.route('/prepare',methods=['GET','POST'])
@login_required
def prepare():
    if request.method=='POST':
        role=request.form.get('job_role','').strip(); jd=request.form.get('job_desc','').strip(); f=request.files.get('resume')
        if not role or not jd or not f or not allowed_file(f.filename):flash('Provide target role, JD and a PDF/DOCX/TXT resume.','error');return render_template('prepare.html')
        fn=secure_filename(f'{current_user.id}_{int(datetime.now().timestamp())}_{f.filename}');path=os.path.join(app.config['UPLOAD_FOLDER'],fn);f.save(path)
        text=read_document(path)
        if len(normalize_text(text)) < 50:
            flash('Could not extract enough text from the uploaded resume. Use a text-based PDF, DOCX, or TXT file.', 'error')
            return render_template('prepare.html')
        try:
            profile = extract_profile(text)
            if not any(profile.get(k) for k in ('skills','projects','experience','certifications','education','achievements')):
                flash('The resume was readable, but no structured candidate evidence could be identified. Check the resume formatting and try again.', 'error')
                return render_template('prepare.html')
            analysis = analyze_resume_jd(profile, text, jd)
            questions = generate_questions(profile, jd)
            if len(questions) < 30:
                flash('The interview question set could not be completed safely from the resume evidence. Please try again.', 'error')
                return render_template('prepare.html')
            # Pre-generate and persist distinct suggested answers so preparation mode never shows placeholders or repeated generic answers.
            suggested_answers = generate_suggested_answers_batch(questions, profile, jd)
            for i, q in enumerate(questions):
                q['suggested_answer'] = suggested_answers[i]
                q['suggested_answer_available'] = True

            s = InterviewSession(
                user_id=current_user.id, job_role=role, job_desc=jd[:10000],
                resume_filename=fn, resume_text=text[:50000],
                profile=json.dumps(profile, ensure_ascii=False),
                jd_analysis=json.dumps(analysis, ensure_ascii=False),
                questions=json.dumps(questions, ensure_ascii=False)
            )
            db.session.add(s)
            db.session.commit()
            return redirect(url_for('result', sid=s.id))
        except Exception:
            db.session.rollback()
            app.logger.exception('Interview preparation failed')
            flash('We could not prepare this interview. Please check the resume and try again.', 'error')
            return render_template('prepare.html')
    return render_template('prepare.html')

@app.route('/results/<int:sid>')
@login_required
def results(sid):
    return redirect(url_for('result', sid=sid))

@app.route('/result/<int:sid>')
@login_required
def result(sid):
    s = owned(sid)
    if not s:
        return redirect(url_for('dashboard'))

    try:
        profile = json.loads(s.profile or '{}')
    except (TypeError, ValueError, json.JSONDecodeError):
        profile = {}

    try:
        questions = json.loads(s.questions or '[]')
    except (TypeError, ValueError, json.JSONDecodeError):
        questions = []

    try:
        analysis = json.loads(s.jd_analysis or '{}')
    except (TypeError, ValueError, json.JSONDecodeError):
        analysis = {}

    # Backward compatibility for sessions created before the schema fix.
    analysis.setdefault('match', analysis.get('match_score', 0))
    analysis.setdefault('jd_skills', find_skills(s.job_desc))
    analysis.setdefault('matched_skills', [])
    analysis.setdefault('missing_skills', [])
    analysis.setdefault('missing_keywords', [])
    analysis.setdefault('keyword_gaps', analysis.get('missing_keywords', []))
    analysis.setdefault('strengths', [])
    analysis.setdefault('priority_skills', analysis.get('missing_skills', []))

    # The result.html template expects resume_suggestions.
    # Older records may contain resume_improvements instead.
    suggestions = analysis.get('resume_suggestions')
    if not isinstance(suggestions, list):
        suggestions = []

    if not suggestions:
        old_suggestions = analysis.get('resume_improvements', [])
        if isinstance(old_suggestions, list):
            suggestions = old_suggestions

    if not suggestions:
        suggestions = [
            'Emphasize verified experience that directly matches the target JD.',
            'Add measurable outcomes to projects or experience where your resume supports them.',
            'Use JD keywords only when they truthfully describe your existing skills and experience.'
        ]

    analysis['resume_suggestions'] = suggestions
    analysis['resume_improvements'] = suggestions

    # Persist the repaired analysis so the same old interview does not
    # fail again on the next visit.
    s.jd_analysis = json.dumps(analysis)
    db.session.commit()

    return render_template(
        'result.html',
        s=s,
        profile=profile,
        skills=profile.get('skills', []),
        questions=questions,
        analysis=analysis
    )

@app.route('/api/transcribe', methods=['POST'])
@login_required
def transcribe_api():
    """Transcribe an uploaded microphone-only recording; no video is accepted."""
    audio = request.files.get('audio')
    if not audio:
        return jsonify({'ok': False, 'error': 'No microphone recording was received.'}), 400
    filename = secure_filename(audio.filename or 'answer.webm')
    content_type = audio.mimetype or 'audio/webm'
    if not content_type.startswith('audio/'):
        return jsonify({'ok': False, 'error': 'Only audio recordings are accepted.'}), 400
    data = audio.read()
    if not data:
        return jsonify({'ok': False, 'error': 'The microphone recording was empty.'}), 400
    if len(data) > 7 * 1024 * 1024:
        return jsonify({'ok': False, 'error': 'The recording is too large. Keep answers under a few minutes.'}), 413
    text = transcribe_audio_bytes(data, filename, content_type)
    if not text:
        return jsonify({'ok': False, 'error': 'Speech transcription failed. You can retry or type the answer manually.'}), 502
    return jsonify({'ok': True, 'text': text})


@app.route('/media-test')
@login_required
def media_test():
    return render_template('media_test.html')

@app.route('/interview/<int:sid>',methods=['GET','POST'])
@login_required
def interview(sid):
    s=owned(sid)
    if not s:return redirect(url_for('dashboard'))
    questions=json.loads(s.questions);answers=json.loads(s.answers);evals=json.loads(s.evaluations); skipped=json.loads(s.integrity or '{}').get('skipped',[]); profile=json.loads(s.profile)
    if request.method=='POST':
        idx=int(request.form.get('index','0')); action=request.form.get('action','answer')
        if idx>=len(questions):return redirect(url_for('analytics',sid=s.id))
        if action=='skip':
            if idx not in skipped:skipped.append(idx)
            integrity=json.loads(s.integrity or '{}');integrity['skipped']=skipped;s.integrity=json.dumps(integrity);db.session.commit()
            return redirect(url_for('interview',sid=s.id))
        answer=request.form.get('answer','').strip()
        if len(answer)<3:flash('Please record a clear answer or choose Skip.','error');return redirect(url_for('interview',sid=s.id))
        q=questions[idx]; ev=evaluate_answer(q,answer,profile,s.job_desc); suggested=generate_suggested_answer(q,profile,s.job_desc)
        answers.append({'index':idx,'question':q,'answer':answer,'suggested_answer':suggested,'created_at':now_ist().isoformat()});evals.append(ev)
        s.answers=json.dumps(answers);s.evaluations=json.dumps(evals);overall,_=compute_analytics(questions,answers,evals);s.readiness_score=overall
        if len(answers)+len(skipped)>=30:s.status='completed'
        db.session.commit();return redirect(url_for('interview',sid=s.id))
    done=len(answers)+len(skipped)>=30
    idx=adaptive_next(questions,answers,evals,skipped) if not done else len(questions)
    answered_count = len(answers) + len(skipped)
    progress = min(100, round((answered_count / 30) * 100))
    current = questions[idx] if not done else None
    if current and not current.get('suggested_answer'):
        current['suggested_answer'] = generate_suggested_answer(current, profile, s.job_desc)
    return render_template('interview.html',s=s,questions=questions,evals=evals,answers=answers,skipped=skipped,idx=idx,done=done,current=current,readiness=s.readiness_score or 0,progress=progress)

@app.route('/suggested-answers/<int:sid>')
@login_required
def suggested_answers(sid):
    s = owned(sid)
    if not s:
        return redirect(url_for('dashboard'))

    try:
        questions = json.loads(s.questions or '[]')
        answers = json.loads(s.answers or '[]')
        evals = json.loads(s.evaluations or '[]')
        profile = json.loads(s.profile or '{}')
    except (TypeError, ValueError, json.JSONDecodeError):
        flash('Could not load this interview data. Please try again.', 'error')
        return redirect(url_for('dashboard'))

    # Suggested answers are intentionally available BEFORE the live interview.
    # Generate missing answers dynamically from the current resume + exact question.
    missing = [i for i, q in enumerate(questions) if not q.get('suggested_answer')]
    if missing:
        batch = generate_suggested_answers_batch(
            [questions[i] for i in missing], profile, s.job_desc
        )
        for offset, idx in enumerate(missing):
            questions[idx]['suggested_answer'] = batch[offset]
            questions[idx]['suggested_answer_available'] = True
        s.questions = json.dumps(questions, ensure_ascii=False)

    # Preserve any answer/evaluation data from an ongoing or completed interview.
    answer_by_index = {a.get('index'): a for a in answers}
    eval_by_index = {a.get('index'): evals[i] for i, a in enumerate(answers) if i < len(evals)}
    items = []
    for i, question in enumerate(questions):
        answer_record = answer_by_index.get(i, {})
        items.append({
            'index': i,
            'question': question,
            'answer': answer_record.get('answer', ''),
            'suggested_answer': question.get('suggested_answer') or generate_suggested_answer(question, profile, s.job_desc),
            'evaluation': eval_by_index.get(i, {})
        })

    db.session.commit()
    return render_template(
        'suggested_answers.html',
        s=s, items=items,
        completed=(s.status == 'completed'),
        pre_interview=(len(answers) == 0)
    )

@app.route('/analytics/<int:sid>')
@login_required
def analytics(sid):
    s=owned(sid)
    if not s:return redirect(url_for('dashboard'))
    questions=json.loads(s.questions);answers=json.loads(s.answers);evals=json.loads(s.evaluations);overall,cat_scores=compute_analytics(questions,answers,evals)
    s.readiness_score=overall;db.session.commit();gaps=skill_gaps(s,evals)
    return render_template('analytics.html',s=s,evals=evals,answers=answers,questions=questions,cat_scores=cat_scores,weak=sorted(cat_scores.items(),key=lambda x:x[1])[:2],gaps=gaps)

@app.route('/skill-gaps/<int:sid>')
@app.route('/skill-gap/<int:sid>')
@login_required
def skill_gap(sid):
    s = owned(sid)
    if not s:
        return redirect(url_for('dashboard'))
    gaps = skill_gaps(s, json.loads(s.evaluations or '[]'))
    return render_template('skill_gap.html', s=s, gaps=gaps)

@app.route('/learning/<int:sid>')
@login_required
def learning(sid):
    s=owned(sid)
    if not s:return redirect(url_for('dashboard'))
    gaps=skill_gaps(s,json.loads(s.evaluations));priority=[g for g in gaps if g['priority'] in ('High','Medium')][:6]
    return render_template('learning.html',s=s,gaps=priority)

@app.route('/resume-improvement/<int:sid>')
@login_required
def resume_improvement(sid):
    s = owned(sid)
    if not s:
        return redirect(url_for('dashboard'))

    try:
        analysis = json.loads(s.jd_analysis or '{}')
    except (TypeError, ValueError, json.JSONDecodeError):
        analysis = {}

    analysis.setdefault('match', analysis.get('match_score', 0))
    analysis.setdefault('missing_skills', [])
    analysis.setdefault('missing_keywords', analysis.get('keyword_gaps', []))
    analysis.setdefault('keyword_gaps', analysis.get('missing_keywords', []))
    analysis.setdefault('matched_skills', [])
    analysis.setdefault('strengths', [])

    suggestions = analysis.get('resume_suggestions')
    if not isinstance(suggestions, list) or not suggestions:
        suggestions = analysis.get('resume_improvements', [])
    if not isinstance(suggestions, list) or not suggestions:
        suggestions = [
            'Emphasize verified experience relevant to this JD.',
            'Add measurable outcomes where supported by your actual work.',
            'Include relevant keywords only when they accurately describe your experience.'
        ]

    analysis['resume_suggestions'] = suggestions
    analysis['resume_improvements'] = suggestions
    s.jd_analysis = json.dumps(analysis)
    db.session.commit()

    return render_template(
        'resume_improvement.html',
        s=s,
        analysis=analysis
    )

@app.route('/history')
@login_required
def history():
    sessions = (
        InterviewSession.query
        .filter_by(user_id=current_user.id)
        .order_by(InterviewSession.created_at.desc())
        .all()
    )
    return render_template('history.html', sessions=sessions)


@app.post('/history/delete/<int:sid>')
@login_required
def delete_session(sid):
    s = owned(sid)
    if not s:
        flash('Interview not found.', 'error')
        return redirect(url_for('history'))
    db.session.delete(s)
    db.session.commit()
    flash('Interview removed from history.', 'success')
    return redirect(url_for('history'))

@app.route('/profile')
@login_required
def profile_home():
    s = InterviewSession.query.filter_by(user_id=current_user.id).order_by(InterviewSession.created_at.desc()).first()
    if not s:
        return redirect(url_for('prepare'))
    return redirect(url_for('profile', sid=s.id))

@app.route('/profile/<int:sid>')
@login_required
def profile(sid):
    s = owned(sid)
    if not s:
        return redirect(url_for('dashboard'))
    try:
        stored_profile = json.loads(s.profile or '{}')
    except (TypeError, ValueError):
        stored_profile = {}

    fields = (
        'skills', 'projects', 'education',
        'certifications', 'achievements', 'experience'
    )

    if s.resume_text and len(normalize_text(s.resume_text)) >= 20:
        try:
            fresh_profile = extract_profile(s.resume_text)
            for field in fields:
                fresh_values = fresh_profile.get(field, [])
                if isinstance(fresh_values, list) and fresh_values:
                    stored_profile[field] = fresh_values
                else:
                    stored_profile.setdefault(field, [])
            for field in ('name', 'email', 'phone'):
                if fresh_profile.get(field):
                    stored_profile[field] = fresh_profile[field]
            stored_profile['evidence'] = fresh_profile.get(
                'evidence', stored_profile.get('evidence', [])
            )
            s.profile = json.dumps(stored_profile, ensure_ascii=False)
            db.session.commit()
        except Exception:
            app.logger.exception('Could not rebuild profile from stored resume')
            db.session.rollback()

    for field in fields:
        if not isinstance(stored_profile.get(field), list):
            stored_profile[field] = []

    return render_template('profile.html', s=s, profile=stored_profile)
@app.route('/api/session/<int:sid>')
@login_required
def api_session(sid):
    s=owned(sid)
    if not s:return jsonify({'error':'forbidden'}),403
    return jsonify({'id':s.id,'questions':json.loads(s.questions),'answers':json.loads(s.answers),'evaluations':json.loads(s.evaluations),'integrity':json.loads(s.integrity or '{}'),'readiness':s.readiness_score})

with app.app_context():db.create_all()

if __name__ == '__main__':
    # Render exposes the HTTP port through the PORT environment variable.
    # Bind to all interfaces so Render's public port scanner can reach Flask.
    port = int(os.getenv('PORT', '5000'))
    host = os.getenv('HOST', '0.0.0.0')
    debug = os.getenv('FLASK_DEBUG', '0') == '1'

    app.run(
        host=host,
        port=port,
        debug=debug
    )