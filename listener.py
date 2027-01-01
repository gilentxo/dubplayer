# listener.py (version in VERSION below): jobs from the page, heartbeat, prepare.
# Started by the launcher cell in Colab. Same code for every project.
B = globals().get('B', '/content/drive/MyDrive/basque-dubbing/')
VERSION = 'N69 less rushed'
POLL = 5
MAX_MIN = globals().get('MAX_MIN', 120)
IDLE_MIN = globals().get('IDLE_MIN', 15)
STOP_AFTER_JOB = globals().get('STOP_AFTER_JOB', True)
UNASSIGN = globals().get('UNASSIGN', True)
import os, sys, json, time, glob, subprocess
import threading, csv, importlib, gc, traceback

P = B + 'temp/'
os.makedirs(P, exist_ok=True)
RUN_ID = str(time.time())
STATE = {'state': 'starting', 'step': ''}
if 'STOP_PREV' in globals():
    STOP_PREV['now'] = True
STOP = {'now': False}
STOP_PREV = STOP

def read_json(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None

class Stopped(Exception):
    pass

def check_stop(rp, job_id):
    # raises Stopped if Stop run was pressed for this job
    try:
        with open(rp[:-len('_result.json')]
                  + '_job.json', encoding='utf-8') as f:
            job = json.load(f)
    except (OSError, ValueError):
        return
    if job.get('action') == 'stop' \
            and job.get('job_id') == job_id:
        print('STOP seen at', time.strftime('%H:%M:%S'))
        raise Stopped('stopped from the page')

def write_json(path, obj):
    # every progress report is also a chance to stop
    if obj.get('status') == 'working' \
            and path.endswith('_result.json'):
        check_stop(path, obj.get('job_id'))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f)

def beat_loop(stop):
    n = 0
    while not stop['now']:
        n += 1
        for bf in glob.glob(P + '*_beat.json'):
            try:
                write_json(bf, {
                    'n': n, 't': time.time(),
                    'state': STATE['state'],
                    'step': STATE['step'],
                    'version': VERSION})
            except Exception:
                pass
        time.sleep(10)

threading.Thread(
    target=beat_loop, args=(STOP,),
    daemon=True).start()

def need(mod, pk):
    try:
        importlib.import_module(mod)
    except Exception:
        print('installing', pk, '...')
        subprocess.run(
            [sys.executable, '-m', 'pip',
             'install', '-q', pk, 'numpy<2.5'])

def video_seconds(path):
    r = subprocess.run(
        ['ffprobe', '-v', 'error',
         '-show_entries', 'format=duration',
         '-of', 'csv=p=0', path],
        capture_output=True, text=True)
    try:
        return round(float(r.stdout.strip()), 2)
    except Exception:
        return None

USED = {}  # which processor each tool used
GPU = {'off': False}

def has_gpu():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False

# GPU Whisper runs as a separate program: its GPU libraries
# (CUDA 12) clash with the ones torch has already loaded
WORKER = '''
import os, sys, json
out = os.fdopen(os.dup(1), 'w')
os.dup2(2, 1)  # library messages must not mix with answers
sys.modules['torch'] = None
import numpy as np
from faster_whisper import WhisperModel
model = WhisperModel('large-v3', device='cuda',
                     compute_type='float16')
for line in sys.stdin:
    q = json.loads(line)
    segs, info = model.transcribe(np.load(q['audio']), **q['kw'])
    words = [[[w.word, w.start, w.end, w.probability]
              for w in (s.words or [])] for s in segs]
    out.write(json.dumps({
        'segs': words, 'language': info.language,
        'prob': info.language_probability}) + chr(10))
    out.flush()
'''
LIBS = '/content/gpu12'
WORK = '/content/' if os.path.isdir('/content') else '/tmp/'

def start_worker():
    dirs = [LIBS + '/nvidia/cublas/lib', LIBS + '/nvidia/cudnn/lib']
    if not all(os.path.isdir(d) for d in dirs):
        print('installing GPU libraries for Whisper ...')
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '-q',
             '--no-deps', '--target', LIBS,
             'nvidia-cublas-cu12', 'nvidia-cudnn-cu12==9.*'],
            check=True)
    with open(WORK + 'whisper_gpu.py', 'w') as f:
        f.write(WORKER)
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = ':'.join(
        dirs + [env.get('LD_LIBRARY_PATH', '')])
    with open(WORK + 'whisper_gpu.log', 'w') as log:
        return subprocess.Popen(
            [sys.executable, WORK + 'whisper_gpu.py'], env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log, text=True)

def gpu_transcribe(audio, kw):
    import numpy as np
    from types import SimpleNamespace as NS
    if 'cuda' not in _WM:
        _WM['cuda'] = start_worker()
    p = _WM['cuda']
    np.save(WORK + 'whisper_in.npy', audio)
    p.stdin.write(json.dumps(
        {'audio': WORK + 'whisper_in.npy', 'kw': kw}) + '\n')
    p.stdin.flush()
    line = p.stdout.readline()
    if not line:
        with open(WORK + 'whisper_gpu.log',
                  errors='replace') as f:
            why = f.read().strip()[-600:]
        raise RuntimeError('the GPU program stopped: ' + why)
    r = json.loads(line)
    segs = [NS(words=[NS(word=w, start=a, end=b, probability=c)
                      for w, a, b, c in s]) for s in r['segs']]
    return segs, NS(language=r['language'],
                    language_probability=r['prob'])

_WM = {}

def whisper(audio, **kw):
    # GPU if there is one, else (or if it fails) processor
    if has_gpu() and not GPU['off']:
        try:
            out = gpu_transcribe(audio, kw)
            USED['whisper'] = 'GPU'
            return out
        except Exception as e:
            print('Whisper failed on the GPU, using the '
                  'processor:', str(e)[-600:])
            GPU['off'] = True
            p = _WM.pop('cuda', None)
            if p:
                p.kill()
    from faster_whisper import WhisperModel
    if 'cpu' not in _WM:
        _WM['cpu'] = WhisperModel('large-v3', device='cpu',
                                  compute_type='int8')
    segs, info = _WM['cpu'].transcribe(audio, **kw)
    segs = list(segs)  # the work happens here
    USED['whisper'] = 'processor'
    return segs, info

def separate(orig, voice, back):
    import soundfile as sf
    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    model = get_model('htdemucs')
    model.eval()
    x, sr = sf.read(orig, dtype='float32',
                    always_2d=True)
    x = x.T
    mean = x.mean()
    std = x.std() + 1e-8
    inp = torch.from_numpy(
        ((x - mean) / std)[None])
    src = None
    for dev in (['cuda'] if has_gpu() else []) + ['cpu']:
        try:
            with torch.no_grad():
                src = apply_model(
                    model, inp, split=True,
                    overlap=0.25, shifts=0, device=dev)[0]
            src = src.cpu().numpy() * std + mean
            USED['demucs'] = 'GPU' if dev == 'cuda' else 'processor'
            break
        except Exception as e:
            if dev == 'cpu':
                raise
            print('voice separation failed on the GPU, using '
                  'the processor:', str(e)[:200])
            model.cpu()
    print('voice separation ran on the', USED['demucs'])
    v = src[model.sources.index('vocals')]
    sf.write(voice, v.T, sr, subtype='PCM_16')
    sf.write(back, (src.sum(axis=0) - v).T, sr,
             subtype='PCM_16')
    del model, src, inp
    gc.collect()
    if has_gpu():
        torch.cuda.empty_cache()

def transcribe_words(voice, wf, lang):
    import librosa
    a = librosa.load(voice, sr=16000,
                     mono=True)[0]
    segs, info = whisper(
        a, language=lang, beam_size=5,
        vad_filter=True, word_timestamps=True)
    print('Whisper ran on the', USED['whisper'])
    rows = [(w.word.strip(), round(w.start, 2),
             round(w.end, 2),
             round(w.probability, 2))
            for s in segs for w in (s.words or [])]
    with open(wf, 'w', newline='',
              encoding='utf-8') as f:
        o = csv.writer(f)
        o.writerow(['word', 'start', 'end', 'prob'])
        o.writerows(rows)
    return rows, info.language, round(
        info.language_probability, 2)

LEN_TOL = 1.0  # seconds; a guess, only for old projects

def fingerprint(path):
    import hashlib
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()

def check_video(proj, vp, page_has_lines):
    # old sound, words and lines must not serve a new video
    A = B + 'audio/' + proj + '/'
    mark = A + 'video.json'
    orig = A + 'original.wav'
    old = [p for p in (
        orig, A + 'voice.wav', A + 'background.wav',
        B + 'scripts/' + proj + '_words.csv',
        P + proj + '_lines.json') if os.path.exists(p)]
    now = fingerprint(vp)
    seen = (read_json(mark) or {}).get('sha1')
    moved = []
    if old and seen != now:
        same = False
        if not seen and os.path.exists(orig):
            a, v = video_seconds(orig), video_seconds(vp)
            same = bool(a and v and abs(a - v) <= LEN_TOL)
            if same:
                print('video check: old project, same length '
                      '(%.1f s): files kept, not proof it is '
                      'the same video' % v)
        if not same:
            if page_has_lines:
                raise RuntimeError(
                    'VIDEO CHANGED: the name "' + proj + '" was '
                    'used for another video, and this project '
                    'already has lines. Make a new project with '
                    'a new name. No file was changed.')
            tag = '_old_' + time.strftime('%Y%m%d_%H%M%S')
            out = B + 'output/' + proj
            for p in old + [out + '_dubbed.mp4',
                            out + '_dub.m4a']:
                if os.path.exists(p):
                    base, ext = os.path.splitext(p)
                    os.rename(p, base + tag + ext)
                    moved.append(os.path.relpath(base + tag + ext, B))
            print('VIDEO CHANGED: old files renamed:')
            for m in moved:
                print('  ', m)
    os.makedirs(A, exist_ok=True)
    with open(mark, 'w', encoding='utf-8') as f:
        json.dump({'name': os.path.basename(vp), 'sha1': now}, f)
    with open(mark, encoding='utf-8') as f:
        assert json.load(f)['sha1'] == now, 'video.json not saved'
    return moved

def run_prepare(job, rp):
    t_all = time.time()
    proj = job['project']
    vn = (job.get('video') or {}).get('name', '')
    vp = B + 'clips/' + vn
    if not os.path.exists(vp):
        raise RuntimeError(
            'video not found in clips/: ' + vn)
    lang = job.get('language')
    moved = check_video(proj, vp, bool(job.get('ctx')))
    A = B + 'audio/' + proj + '/'
    os.makedirs(A, exist_ok=True)
    os.makedirs(B + 'scripts', exist_ok=True)
    orig = A + 'original.wav'
    voice = A + 'voice.wav'
    back = A + 'background.wav'
    wf = B + 'scripts/' + proj + '_words.csv'
    secs, skipped = {}, []
    USED.clear()

    def rep(step, msg):
        STATE['state'] = 'working'
        STATE['step'] = step
        print(step, '|', msg)
        write_json(rp, {
            'status': 'working',
            'job_id': job['job_id'],
            'run': RUN_ID, 'step': step,
            'message': msg,
            'elapsed_s': round(
                time.time() - t_all)})

    rep('1 of 4', 'installing tools '
        '(first time in a session: a few minutes)')
    t = time.time()
    need('demucs', 'demucs')
    need('faster_whisper', 'faster-whisper')
    need('librosa', 'librosa')
    need('soundfile', 'soundfile')
    secs['install'] = round(time.time() - t, 1)
    rep('2 of 4', 'taking the sound from the video')
    if not os.path.exists(orig):
        subprocess.run(
            ['ffmpeg', '-y', '-v', 'error',
             '-i', vp, '-vn', '-ac', '2',
             '-ar', '44100', orig], check=True)
    else:
        skipped.append('original.wav')
    if os.path.exists(voice) \
            and os.path.exists(back):
        skipped.append('voices already separated')
    else:
        rep('3 of 4', 'separating voice and '
            'background (Demucs, about 2 minutes '
            'for 1 minute of video)')
        t = time.time()
        separate(orig, voice, back)
        secs['demucs'] = round(time.time() - t, 1)
    lang_seen, prob = lang, None
    if os.path.exists(wf):
        skipped.append('words already listed')
        with open(wf, encoding='utf-8-sig') as f:
            rows = [(r['word'],) for r in
                    csv.DictReader(f)]
    else:
        rep('4 of 4', 'listening to every word '
            '(Whisper; the first time it downloads '
            '3 GB, then about 2 minutes per minute '
            'of video)')
        t = time.time()
        rows, lang_seen, prob = transcribe_words(
            voice, wf, lang)
        secs['whisper'] = round(time.time() - t, 1)
    with open(wf, encoding='utf-8-sig') as f:
        first = [r['word'] for r in
                 csv.DictReader(f)][:25]
    return {
        'status': 'done',
        'job_id': job['job_id'],
        'action': 'prepare', 'notebook': VERSION,
        'answered_at': time.strftime(
            '%Y-%m-%d %H:%M:%S'),
        'project': proj, 'words': len(rows),
        'language': lang_seen,
        'language_probability': prob,
        'video_seconds': video_seconds(vp),
        'seconds': secs, 'skipped': skipped,
        'gpu_found': has_gpu(), 'ran_on': dict(USED),
        'renamed_old': moved,
        'total_s': round(time.time() - t_all),
        'first_words': ' '.join(first),
        'files': ['audio/' + proj + '/original.wav',
                  'audio/' + proj + '/voice.wav',
                  'audio/' + proj + '/background.wav',
                  'scripts/' + proj + '_words.csv']}

PROMPTS = {
 'lines.v1': (
  'This video has the dialogue below: word '
  'number | start | end | word. Punctuation '
  'was lost. Using the sound and the '
  'picture, group the words into WHOLE '
  'sentences, each spoken by ONE person. A '
  'short shout or reply is its own sentence. '
  'Use every word once, in order, and change '
  'no word. Answer ONLY with a JSON list of '
  'objects with the keys last (number of the '
  'last word), text (the sentence with '
  'punctuation), person (P1, P2, ..., the '
  'same label for the same person), gender '
  '(M or W) and sure (yes or no).\n'),
 'translate.plain.v1': (
  'Translate these English film dialogue '
  'sentences into natural spoken Basque '
  'for dubbing. Columns: n | speaker | '
  'maximum characters | English. Keep tone '
  'and meaning, stay near the maximum, '
  'plain text with punctuation. Answer '
  'ONLY with a JSON list of objects with '
  'the keys n and basque.\n'),
 'translate.context.v1': (
  'Translate these English film dialogue '
  'sentences into natural spoken Basque '
  'for dubbing. Columns: n | speaker | '
  'maximum characters | seconds | context | '
  'English. Natural Basque comes first; the '
  'context is advice only. "pause after word '
  'K" means the actor stops for a moment '
  '(< 1 to 2 s, / 2 to 5 s, // 5 to 10 s) '
  'after the K-th English word: keep a '
  'natural break at about the same place in '
  'the Basque. "starts" and "ends" tell what '
  'the actor\'s mouth does on the first and '
  'last sound of the English line (lips '
  'closing = p b m, teeth on lip = f v, open '
  'O): when it is natural, start or end the '
  'Basque with a similar mouth movement. Stay '
  'near the maximum characters. Keep tone and '
  'meaning. Plain text with punctuation. '
  'Answer ONLY with a JSON list of objects '
  'with the keys n and basque.\n'),
}
PROMPTS['translate.natural.v10'] = (
 'Translate these English film dialogue '
 'sentences into natural spoken Basque for '
 'dubbing. {VIDEO}The sentences are consecutive '
 'lines of one video: use the neighbouring '
 'lines to understand what words like "it" or '
 '"that" refer to. Columns: n | speaker | '
 'context | English. '
 'Rules: 1) Natural, correct spoken Basque '
 'comes first. 2) Translate the WHOLE English '
 'line: every clause and detail, as complete '
 'sentences with their verbs. 3) There is NO '
 'length limit: never shorten, summarise or '
 'drop words to save time; the voice will be '
 'sped up later to fit. '
 '4) The context is advice only: "pause after '
 'word K" means the actor stops for a moment '
 'after the K-th English word, so keep a '
 'natural break near that place; "starts" and '
 '"ends" tell what the actor\'s mouth does on '
 'the first and last sound (lips closing = p b '
 'm, teeth on lip = f v, open O): when it is '
 'natural, use a similar mouth movement. Plain '
 'text with punctuation. Answer ONLY with a JSON '
 'list of objects with the keys n and basque.\n'
 'The English may have no punctuation: decide '
 'from the neighbouring lines whether a line is '
 'a question. A "so" that closes or follows a '
 'statement is a conclusion, not a question. '
 'Add nothing that is not in the English: no '
 'fillers, tags or exclamations.\n')
FILLERS = (
 'Fillers: 1) When the speaker talks ABOUT a filler '
 'word or verbal habit (says that they say it), '
 'never leave the English word: use a natural Basque '
 'filler from casual speech, not a Spanish one. '
 '2) Words used '
 'only as padding (such as just, like, um, you '
 'know) carry no meaning: never turn them into an '
 'extra phrase, and never add padding of your own. '
 '3) A short English word (such as just, so, really, '
 'even) must never become a long phrase: use a Basque '
 'form about as short, such as a particle or the verb '
 'form itself, or leave it out. Speaking time matters. '
 'This overrides the rule to keep every detail.\n')
NO_ERDARA = (
 'No erdarakadak at all: never use a Spanish '
 'word, filler, expression or calque where this is '
 'Basque speech, however common it is in the '
 'street. Use a Basque form. If a line already has '
 'one, replace it. Names of people, places and '
 'brands stay as they are.\n')
FILLERS += NO_ERDARA
MEANING = (
 'Translate what the speaker means in this '
 'context, not the English image: when the English '
 'uses a figure of speech, idiom or set phrase that '
 'would not be natural in Basque, say the meaning '
 'as a Basque speaker would in everyday talk. Do '
 'not add ideas that are not there.\n')
FILLERS += MEANING
FILLERS += (
 'Use common everyday words that are easy to say '
 'aloud. Avoid long, bookish or rarely heard '
 'derived forms when a plainer way of saying the '
 'same thing exists.\n')
FILLERS += (
 'A word the speaker talks ABOUT stays in quotes '
 'and at about the same point of the sentence as '
 'in the English (early, middle or end): do not '
 'move it to the front.\n')
CHECK_ONLY = (
 'Change a line ONLY to fix a real error of '
 'spelling, grammar or meaning. Do not reword, '
 'reorder or make more formal a line that a '
 'speaker could say as it is.\n')
PROMPTS['translate.natural.v10'] += FILLERS
PROMPT_STATUS = 'candidate: not yet chosen as final'

API = ('https://generativelanguage.'
       'googleapis.com/v1beta/models/')

KEY = {}

def api_key():
    if not KEY.get('v'):
        from google.colab import userdata
        KEY['v'] = userdata.get('GEMINI_API_KEY')
    return KEY['v']

def norm(w):
    return ''.join(c for c in w.lower()
                   if c.isalnum())

def pause_mark(d):
    if d < 1.0:
        return None
    if d < 2.0:
        return '<'
    if d < 5.0:
        return '/'
    if d < 10.0:
        return '//'
    return None

def start_of(ws):
    k = 0
    if len(ws) > 1 and ws[0]['p'] < 0.3 \
            and len(norm(ws[0]['w'])) <= 3:
        k = 1
    s, e = ws[k]['s'], ws[k]['e']
    if e - s > 0.8:
        s = e - 0.5
    return s

# Gemini takes 100 MB in one request and the video grows by
# a third when encoded, so 70 MB leaves room for the text
VIDEO_MAX = 70e6

def gem_json(prompt, video_path, models=(
        'gemini-3.8-flash',
        'gemini-3.5-flash-lite'), fps=2):
    import requests, base64
    try:
        from google.colab import userdata
        key = api_key()
    except Exception as e:
        raise RuntimeError(
            'no GEMINI_API_KEY in Colab Secrets '
            '(Notebook access must be on): '
            + type(e).__name__)
    parts = [{'text': prompt}]
    if video_path:
        data = open(video_path, 'rb').read()
        if len(data) > VIDEO_MAX:
            raise RuntimeError(
                'video is %.0f MB, over the 70 MB limit for '
                'one request' % (len(data) / 1e6))
        print('  sending the video to Gemini: %.1f MB'
              % (len(data) / 1e6))
        parts.insert(0, {
            'inline_data': {
                'mime_type': 'video/mp4',
                'data': base64.b64encode(
                    data).decode()},
            'video_metadata': {'fps': fps}})
    body = {'contents': [{'parts': parts}],
            'generationConfig': {
                'temperature': 0,
                'responseMimeType':
                'application/json'}}
    last = ''
    for mdl in models:
        r = None
        for k in range(3):
            try:
                r = requests.post(
                    API + mdl + ':generateContent',
                    headers={'x-goog-api-key': key},
                    json=body,
                    timeout=300 if video_path else 120)
            except requests.exceptions.RequestException as e:
                r = None
                last = mdl + ' ' + type(e).__name__
                print('  ', mdl, 'no reply:',
                      type(e).__name__)
                if k == 0:
                    continue
                break
            print('  ', mdl, 'status', r.status_code)
            if r.status_code == 503:
                time.sleep(30)
                continue
            if r.status_code == 429 and k == 0:
                time.sleep(65)
                continue
            break
        if r is None:
            continue
        if r.status_code != 200:
            last = mdl + ' ' + str(
                r.status_code) + ' ' + r.text[:150]
            continue
        try:
            c = r.json()['candidates'][0]
            ans = json.loads(''.join(
                p.get('text', '')
                for p in c['content']['parts']))
            return ans, mdl
        except Exception as e:
            last = 'answer not readable: ' + str(e)
    raise RuntimeError('Gemini gave no answer: '
                       + last)

def build_lines(words, ans, split=10.0):
    info = {}
    for a in ans:
        k = int(a['last'])
        if 0 <= k < len(words):
            info[k] = a
    info.setdefault(len(words) - 1, {
        'person': 'P1', 'gender': 'M', 'text': ''})
    out, p0 = [], 0
    for k in sorted(info):
        ws = words[p0:k + 1]
        p0 = k + 1
        if not ws:
            continue
        a = info[k]
        tok = [t for t in str(
            a.get('text', '')).split() if norm(t)]
        if [norm(t) for t in tok] \
                != [norm(w['w']) for w in ws]:
            tok = [w['w'] for w in ws]
        groups = [[0]]
        for i in range(1, len(ws)):
            if ws[i]['s'] - ws[i - 1]['e'] >= split:
                groups.append([])
            groups[-1].append(i)
        for g in groups:
            sub = [ws[i] for i in g]
            marks = []
            for j in range(1, len(sub)):
                d = sub[j]['s'] - sub[j - 1]['e']
                m = pause_mark(d)
                if m:
                    marks.append({
                        'pos': j, 'mark': m,
                        'sure': 'no',
                        'source': 'auto',
                        'time': '%.2f' % sub[j]['s']})
            out.append({
                'start': round(start_of(sub), 3),
                'end': round(sub[-1]['e'], 3),
                'who': str(a.get('person', 'P1')),
                'gen': str(a.get('gender',
                                 'M'))[:1].upper(),
                'sure': str(a.get('sure', '')),
                'text': ' '.join(tok[i] for i in g),
                'marks': marks})
    return out

PROMPTS['subs.v1'] = (
 'This video has dialogue subtitles burned into '
 'the picture. Read them. Ignore any text that '
 'stays on screen through the whole video, and '
 'logos or watermarks. Give ONE object for EVERY '
 'separate subtitle, even a very brief one; never '
 'join two subtitles. Copy the words '
 'exactly as written; add nothing that is not in '
 'a subtitle. Answer ONLY with a JSON list of '
 'objects with the keys start and end (seconds '
 'from the beginning, as numbers, when the text '
 'is on screen), text, person (P1, P2, ..., the '
 'same label for the same person, judged by sound '
 'and picture), gender (M or W), sure (yes or '
 'no), shot and shot_sure (yes or no). shot is '
 'what the picture shows while that line is said: '
 'W = wide shot, people small; M = a person from '
 'the thighs or waist up to the top of the head; '
 'CU = the face fills much of the picture; N = '
 'the person speaking is NOT visible and someone '
 'else is on screen. Check who is speaking by the '
 'voice before choosing: a large face is not CU '
 'if it is the listener. Look closely at very '
 'short lines. Also give tone: a few English '
 'words on the intonation and energy of the '
 'original voice (such as "calm statement" or '
 '"quick question"); no emotion words, and never '
 'accent, age or gender. Below are words heard in the sound, with '
 'their times. Look at the picture at each of '
 'those times so that no subtitle is missed. '
 'Write only text that is really shown, never '
 'text that is only heard.\n')
JOIN_GAP = 0.5  # chosen after seeing clipB

def subtitle_lines(words, subs):
    # subtitles give the text, Whisper the times
    import difflib
    subs = sorted(subs, key=lambda s: float(s['start']))
    toks = [(i, t) for i, s in enumerate(subs)
            for t in str(s['text']).split() if norm(t)]
    sm = difflib.SequenceMatcher(
        None, [norm(t) for _, t in toks],
        [norm(w['w']) for w in words], autojunk=False)
    hit, used = {}, set()
    for a, b, n in sm.get_matching_blocks():
        for q in range(n):
            w, s = words[b + q], subs[toks[a + q][0]]
            if (float(s['start']) - 3 <= w['s']
                    and w['e'] <= float(s['end']) + 3):
                hit[a + q] = w
                used.add(b + q)
    out, k = [], 0
    for i, s in enumerate(subs):
        tok = [t for t in str(s['text']).split()
               if norm(t)]
        if not tok:
            continue
        cs, ce = float(s['start']), float(s['end'])
        ws = []
        for j, t in enumerate(tok):
            w = hit.get(k + j)
            d = max(ce - cs, 0.2) / len(tok)
            ws.append({
                'w': t,
                's': w['s'] if w else cs + j * d,
                'e': w['e'] if w else cs + (j + 1) * d,
                'p': w['p'] if w else 1.0,
                'own': bool(w)})
        k += len(tok)
        who = str(s.get('person', 'P1'))
        prev = out[-1] if out else None
        if (prev and prev['who'] == who
                and prev['ws'][-1]['own'] and ws[0]['own']
                and not prev['ws'][-1]['w'].endswith(
                    ('.', '?', '!'))
                and ws[0]['s'] - prev['ws'][-1]['e']
                < JOIN_GAP):
            prev['ws'] += ws
        else:
            out.append({'who': who, 'ws': ws, 'sub': s})
    lines = []
    for item in out:
        s, ws = item['sub'], item['ws']
        tok = [w['w'] for w in ws]
        marks = []
        for j in range(1, len(ws)):
            a, b = ws[j - 1], ws[j]
            m = pause_mark(b['s'] - a['e'])
            if m and a['own'] and b['own']:
                marks.append({
                    'pos': j, 'mark': m, 'sure': 'no',
                    'source': 'auto',
                    'time': '%.2f' % b['s']})
        end = max(w['e'] for w in ws)
        heard = sum(w['own'] for w in ws)
        lines.append({
            'start': round(max(0, min(
                start_of(ws), end - 0.2)), 3),
            'end': round(end, 3),
            'who': str(s.get('person', 'P1')),
            'gen': str(s.get('gender', 'M'))[:1].upper(),
            'sure': str(s.get('sure', '')),
            'shot': str(s.get('shot', '')).upper(),
            'shot_sure': str(s.get('shot_sure', '')),
            'tone': str(s.get('tone', ''))[:80],
            'text': ' '.join(tok), 'marks': marks,
            'heard': '%d of %d' % (heard, len(tok))})
    lines.sort(key=lambda l: l['start'])
    for n, l in enumerate(lines):
        if not l['heard'].startswith('0 of'):
            continue
        low = lines[n - 1]['end'] if n else 0
        high = (lines[n + 1]['start']
                if n + 1 < len(lines) else 1e9)
        free = [(abs(w['s'] - l['start']), i)
                for i, w in enumerate(words)
                if i not in used and w['s'] >= low
                and w['e'] <= high
                and abs(w['s'] - l['start']) <= 1.0]
        if free:
            i = min(free)[1]
            used.add(i)
            l['start'] = words[i]['s']
            l['end'] = words[i]['e']
    extra = [w['w'] for i, w in enumerate(words)
             if i not in used]
    return lines, extra

PROMPTS['srt.v1'] = (
 'This video has the dialogue below, already '
 'divided into sentences: n | start | end | '
 'sentence. For EACH sentence, using the sound '
 'and the picture, answer with the keys n, person '
 '(P1, P2, ..., the same label for the same '
 'person), gender (M or W), sure (yes or no), '
 'shot and shot_sure (yes or no). shot is what '
 'the picture shows while it is said: W = wide '
 'shot, people small; M = a person from the '
 'thighs or waist up to the top of the head; CU = '
 'the face fills much of the picture; N = the '
 'person speaking is NOT visible and someone else '
 'is on screen. Answer ONLY with a JSON list, one '
 'object for every sentence.\n')

ABBR = ('mr', 'mrs', 'ms', 'dr', 'st', 'jr',
        'sr', 'vs', 'mt')
SPLIT_S = 10.0  # a sentence is cut only at this silence

def srt_sentences(text):
    # whole sentences from the subtitles, with their times
    import re

    def sec(x):
        m = re.search(r'(\d+):(\d+):(\d+)[,.](\d+)', x)
        if not m:
            return None
        h, mi, se, ms = m.groups()
        return (int(h) * 3600 + int(mi) * 60 + int(se)
                + float('0.' + ms))

    def ends(t):
        t = t.rstrip('"\'\u201d\u2019')
        if t.endswith(('...', '\u2026')) or not t \
                or t[-1] not in '.?!':
            return False
        return t.lower().rstrip('.') not in ABBR

    toks = []
    for blk in re.split(r'\n\s*\n',
                        text.replace('\r', '')):
        rows = [r for r in blk.split('\n') if r.strip()]
        k = next((i for i, r in enumerate(rows)
                  if '-->' in r), None)
        if k is None:
            continue
        a, b = rows[k].split('-->')[:2]
        cs, ce = sec(a), sec(b)
        if cs is None or ce is None:
            continue
        cue = []
        for raw in rows[k + 1:]:
            x = re.sub(r'<[^>]*>|\{[^}]*\}', '', raw)
            x = x.replace('\u2019', "'")
            x = re.sub(r'\[[^\]]*\]|\([^)]*\)', '', x)
            dash = bool(re.match(
                r'^\s*[-\u2013\u2014]', x))
            x = re.sub(r'^\s*[-\u2013\u2014]\s*', '', x)
            x = re.sub(r"^\s*[A-Z][A-Z .'-]{1,20}:\s*",
                       '', x)
            for j, t in enumerate(x.split()):
                if norm(t):
                    cue.append((t, dash and j == 0))
        d = max(ce - cs, 0.2) / max(1, len(cue))
        for j, (t, brk) in enumerate(cue):
            toks.append((t, brk, cs + j * d,
                         cs + (j + 1) * d))
    out, cur = [], []

    def close():
        if cur:
            out.append({
                'text': ' '.join(c[0] for c in cur),
                'start': round(cur[0][2], 3),
                'end': round(cur[-1][3], 3)})
            del cur[:]

    for t in toks:
        if cur and (t[1] or t[2] - cur[-1][3] >= SPLIT_S):
            close()
        cur.append(t)
        if ends(t[0]):
            close()
    close()
    return out

def srt_text(job):
    # from the page, else from clips/
    if job.get('subs'):
        return job['subs']
    vn = (job.get('video') or {}).get('name', '')
    for nm in (os.path.splitext(vn)[0], job['project']):
        p = B + 'clips/' + nm + '.srt'
        if os.path.exists(p):
            with open(p, encoding='utf-8-sig',
                      errors='replace') as f:
                return f.read()
    return ''

def run_lines(job, rp, t_all):
    proj = job['project']
    vn = (job.get('video') or {}).get('name', '')
    vp = B + 'clips/' + vn
    wf = B + 'scripts/' + proj + '_words.csv'
    lf = P + proj + '_lines.json'

    def rep(step, msg):
        STATE['state'] = 'working'
        STATE['step'] = step
        print(step, '|', msg)
        write_json(rp, {
            'status': 'working',
            'job_id': job['job_id'],
            'run': RUN_ID, 'step': step,
            'message': msg,
            'elapsed_s': round(
                time.time() - t_all)})

    srt = '' if job.get('burned') else srt_text(job)
    srt_id = ''
    if srt:
        import hashlib
        srt_id = 'srt1' + hashlib.sha1(
            srt.encode('utf-8')).hexdigest()[:8]
    if os.path.exists(lf):
        d = read_json(lf)
        ver = (d or {}).get('ver', '')
        if d and d.get('lines') and (
                ver == 'subs6' if job.get('burned')
                else ver == srt_id if srt
                else not d.get('burned')
                and not ver.startswith('srt')):
            print('lines already made: reused')
            return {'lines': d['lines'],
                    'lines_skipped': True}
    base = os.path.splitext(vn)[0]
    burned = bool(job.get('burned'))
    if burned:
        with open(wf, encoding='utf-8-sig') as f:
            words = [{'w': r['word'].strip(),
                      's': float(r['start']),
                      'e': float(r['end']),
                      'p': float(r['prob'])}
                     for r in csv.DictReader(f)
                     if norm(r['word'])]
        words.sort(key=lambda w: w['s'])
        rep('lines 1 of 2', 'asking Gemini to read the '
            'burned-in subtitles and say who speaks')
        heard = '\n'.join('%.2f %s' % (w['s'], w['w'])
                          for w in words)
        ans, mdl = gem_json(
            PROMPTS['subs.v1'] + heard, vp, fps=5)
        if not ans:
            raise RuntimeError(
                'no burned-in subtitles were read')
        rep('lines 2 of 2', 'timing the subtitles '
            'with the heard words')
        L, extra = subtitle_lines(words, ans)
        write_json(lf, {
            'format': 'dublines1', 'model': mdl,
            'burned': True, 'ver': 'subs6', 'raw': ans, 'lines': L})
        print('====== LINES (from subtitles) ======')
        for i, l in enumerate(L):
            print('%d) %.2f-%.2f %s %s | words heard %s'
                  % (i + 1, l['start'], l['end'],
                     l['who'], l['gen'], l['heard']))
            print('  EN:', l['text'])
        print('heard but not in the subtitles:',
              ' '.join(extra) or 'none')
        return {'lines': L, 'lines_model': mdl,
                'not_in_subtitles': ' '.join(extra)}
    if srt:
        with open(wf, encoding='utf-8-sig') as f:
            words = [{'w': r['word'].strip(),
                      's': float(r['start']),
                      'e': float(r['end']),
                      'p': float(r['prob'])}
                     for r in csv.DictReader(f)
                     if norm(r['word'])]
        words.sort(key=lambda w: w['s'])
        subs = srt_sentences(srt)
        if not subs:
            raise RuntimeError(
                'no sentences found in the .srt')
        rep('lines 1 of 2', 'asking Gemini who says '
            'each sentence of the .srt')
        table = '\n'.join(
            '%d | %.2f | %.2f | %s' % (
                i + 1, x['start'], x['end'], x['text'])
            for i, x in enumerate(subs))
        ans, mdl = gem_json(
            PROMPTS['srt.v1'] + table, vp, fps=5)
        got = {}
        for o in ans:
            try:
                got[int(o['n'])] = o
            except Exception:
                pass
        miss = []
        for i, x in enumerate(subs):
            o = got.get(i + 1)
            if not o:
                miss.append(i + 1)
                o = {}
            for k, dflt in (('person', 'P1'),
                            ('gender', 'M'), ('sure', 'no'),
                            ('shot', ''), ('shot_sure', '')):
                x[k] = o.get(k, dflt)
        rep('lines 2 of 2', 'timing the sentences '
            'with the heard words')
        L, extra = subtitle_lines(words, subs)
        write_json(lf, {
            'format': 'dublines1', 'model': mdl,
            'ver': srt_id, 'lines': L})
        print('====== LINES (from the .srt) ======')
        for i, l in enumerate(L):
            print('%d) %.2f-%.2f %s %s | words heard %s'
                  % (i + 1, l['start'], l['end'],
                     l['who'], l['gen'], l['heard']))
            print('  EN:', l['text'])
        print('no speaker answer for sentences:',
              miss or 'none')
        print('heard but not in the .srt:',
              ' '.join(extra) or 'none')
        return {'lines': L, 'lines_model': mdl,
                'not_in_subtitles': ' '.join(extra)}
    rows = []
    with open(wf, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if norm(r['word']):
                rows.append({
                    'w': r['word'].strip(),
                    's': float(r['start']),
                    'e': float(r['end']),
                    'p': float(r['prob'])})
    rows.sort(key=lambda w: w['s'])
    rep('lines 1 of 2', 'asking Gemini (video and '
        'words) to group the words into sentences '
        'and say who speaks')
    table = '\n'.join(
        '%d | %.2f | %.2f | %s' % (
            i, w['s'], w['e'], w['w'])
        for i, w in enumerate(rows))
    pr = PROMPTS['lines.v1'] + table
    ans, mdl = gem_json(pr, vp)
    rep('lines 2 of 2', 'building the lines')
    L = build_lines(rows, ans)
    write_json(lf, {'format': 'dublines1',
                    'model': mdl,
                    'made': time.strftime(
                        '%Y-%m-%d %H:%M:%S'),
                    'lines': L})
    print('====== LINES ======')
    for i, l in enumerate(L):
        print('%d) %.2f-%.2f %s %s%s' % (
            i + 1, l['start'], l['end'], l['who'],
            l['gen'], '  <- CHECK SPEAKER'
            if l['sure'] == 'no' else ''))
        print('  EN:', l['text'])
    return {'lines': L, 'lines_model': mdl}

_CMU = {}

def cmu():
    if not _CMU:
        need('cmudict', 'cmudict')
        import cmudict
        _CMU['d'] = cmudict.dict()
    return _CMU['d']

CU_MIN = 0.30
FEW = 0.5
JUMP = 1.5
NEAR = 0.02
EDGE = 0.15
MIN_FR = 3
FACE_FPS = 10
MODEL_URL = ('https://storage.googleapis.com/'
             'mediapipe-models/face_landmarker/'
             'face_landmarker/float16/1/'
             'face_landmarker.task')

def find_cuts(vp):
    from scenedetect import detect, ContentDetector
    sc = detect(vp, ContentDetector(threshold=27.0))
    def sec(t):
        return t.seconds if hasattr(
            t, 'seconds') else t.get_seconds()
    return [round(sec(x[0]), 3) for x in sc][1:]

def face_track(vp):
    import urllib.request
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    mf = '/content/face_landmarker.task'
    if not os.path.exists(mf):
        urllib.request.urlretrieve(MODEL_URL, mf)
    lm = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(
                model_asset_path=mf),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=3))
    cap = cv2.VideoCapture(vp)
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / FACE_FPS)))
    out, i = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if ok:
                rgb = cv2.cvtColor(
                    fr, cv2.COLOR_BGR2RGB)
                img = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb)
                res = lm.detect(img)
                hs = []
                for f in res.face_landmarks:
                    ys = [p.y for p in f]
                    hs.append(max(ys) - min(ys))
                out.append([round(i / fps, 3),
                            round(max(hs), 4)
                            if hs else None])
        i += 1
    cap.release()
    return out, int(W), int(H)

def analyse(ctx, cuts, faces, W, H):
    import numpy as np
    ratio = H / W

    def stats(a, b):
        fr = [h for t, h in faces if a <= t <= b]
        hv = [h for h in fr if h]
        return hv, len(fr)

    cu, shots = [], []
    for l in ctx:
        a, b = float(l['start']), float(l['end'])
        hv, n = stats(a, b)
        flags = []
        size = ''
        if not hv:
            tier = '?'
            flags.append('no face')
        else:
            med = float(np.median(hv))
            p90 = float(np.percentile(hv, 90))
            sz = med * ratio
            size = round(sz, 3)
            tier = 'CU' if sz >= CU_MIN else 'M'
            if len(hv) / max(n, 1) < FEW:
                flags.append('few frames')
            if med > 0 and p90 / med > JUMP:
                flags.append('jump')
            if abs(sz - CU_MIN) < NEAR:
                flags.append('near limit')
        sure = 'no' if flags else 'yes'
        g = l.get('shot')
        if g in ('W', 'M', 'CU', 'N'):
            # Gemini sees who speaks; face size only checks
            face = tier
            tier, flags = g, []
            if g == 'N':
                flags.append('N: face size cannot check')
            elif (face == 'CU') != (g == 'CU') or face == '?':
                flags.append('face size says ' + face)
            if l.get('shot_sure') == 'no':
                flags.append('Gemini unsure')
            sure = 'no' if flags else 'yes'
        cu.append({
            'n': l['n'], 'tier': tier, 'size': size,
            'face': int(round(
                100 * len(hv) / max(n, 1))),
            'sure': sure,
            'flags': ';'.join(flags)})
        words = len(str(l.get('text', '')).split())
        for c in cuts:
            if not (a + EDGE <= c <= b - EDGE) \
                    or words < 2:
                continue
            nxt = min([x for x in cuts if x > c]
                      + [b])
            h2, n2 = stats(c, min(nxt, b))
            if n2 == 0 or len(h2) < MIN_FR \
                    or len(h2) / n2 < 0.5:
                t2 = '?'
            else:
                t2 = ('CU' if float(np.median(h2))
                      * ratio >= CU_MIN else 'M')
            f = (c - a) / max(0.01, b - a)
            pos = max(1, min(words - 1,
                             int(round(f * words))))
            shots.append({'n': l['n'], 'pos': pos,
                          'mark': t2,
                          'time': '%.2f' % c})
    return {'cu': cu, 'shots': shots,
            'cuts': len(cuts)}

def run_marks(job, rp, t_all, made):
    proj = job['project']
    vn = (job.get('video') or {}).get('name', '')
    vp = B + 'clips/' + vn
    ctx = job.get('ctx') or []
    if not ctx and made:
        ctx = [{'n': i + 1, 'start': l['start'],
                'end': l['end'], 'text': l['text'],
                'shot': l.get('shot'),
                'shot_sure': l.get('shot_sure')}
               for i, l in enumerate(made)]

    def rep(step, msg):
        STATE['state'] = 'working'
        STATE['step'] = step
        print(step, '|', msg)
        write_json(rp, {
            'status': 'working',
            'job_id': job['job_id'],
            'run': RUN_ID, 'step': step,
            'message': msg,
            'elapsed_s': round(
                time.time() - t_all)})

    rep('marks 1 of 3', 'installing tools')
    need('scenedetect', 'scenedetect')
    need('mediapipe', 'mediapipe')
    need('cv2', 'opencv-python')
    cf = P + proj + '_faces.json'
    sig = [vn, os.path.getsize(vp)]
    d = read_json(cf)
    if d and d.get('sig') == sig:
        cuts, faces = d['cuts'], d['faces']
        W, H = d['wh']
        print('cuts and face sizes: reused')
    else:
        rep('marks 2 of 3', 'looking for cuts, then '
            'measuring face sizes in the picture')
        cuts = find_cuts(vp)
        faces, W, H = face_track(vp)
        write_json(cf, {'sig': sig, 'cuts': cuts,
                        'faces': faces,
                        'wh': [W, H]})
    rep('marks 3 of 3', 'deciding close-ups and '
        'shot changes')
    r = analyse(ctx, cuts, faces, W, H)
    print('picture', W, 'x', H, '| cuts:', cuts)
    print('line | size | face% | tier | sure | flags')
    for c in r['cu']:
        print(c['n'], '|', c['size'], '|', c['face'],
              '|', c['tier'], '|', c['sure'], '|',
              c['flags'])
    print('shot marks inside lines:', r['shots']
          or 'none')
    r['cut_times'] = cuts
    return r

def lk(w):
    import re
    return re.sub(r"[^A-Za-z']", '', w).strip(
        "'").lower()

def run_lipsounds(job, rp, t_all, made):
    need('cmudict', 'cmudict')
    import re
    D = cmu()
    ctx = job.get('ctx') or made or []
    LIPS, TEETH, OPEN = (
        {'P', 'B', 'M'}, {'F', 'V'}, {'AO', 'OW'})

    def groups(ph):
        g = set()
        for p in ph:
            b = re.sub(r'[0-9]', '', p)
            if b in LIPS:
                g.add('L')
            if b in TEETH:
                g.add('T')
            if b in OPEN:
                g.add('O')
        return g

    words = set()
    for l in ctx:
        for w in str(l.get('text', '')).split():
            if lk(w):
                words.add(lk(w))
    lip, missing = {}, []
    for k in sorted(words):
        if k not in D:
            lip[k] = {'tag': '', 'varies': False}
            missing.append(k)
            continue
        sets = [groups(v) for v in D[k]]
        lip[k] = {'tag': ''.join(sorted(sets[0])),
                  'varies': any(
                      x != sets[0] for x in sets)}
    print('lip sounds:', len(lip), 'words | not in '
          'the dictionary:', missing or 'none')
    return {'lip': lip, 'lip_missing': missing}

def edge_sound(text, first):
    import re
    D = cmu()
    ws = [lk(w) for w in str(text).split()
          if lk(w)]
    if not ws:
        return ''
    w = ws[0] if first else ws[-1]
    if w not in D:
        return ''
    ph = re.sub(r'[0-9]', '',
                D[w][0][0 if first else -1])
    if ph in ('P', 'B', 'M'):
        return 'lips closing'
    if ph in ('F', 'V'):
        return 'teeth on lip'
    if ph in ('AO', 'OW'):
        return 'open O'
    return ''

def context_of(l):
    bits = []
    for m in l.get('marks', []):
        if m.get('mark') in ('<', '/', '//') \
                and int(m.get('pos', 0)) > 0:
            bits.append('pause %s after word %d'
                        % (m['mark'], int(m['pos'])))
    a = edge_sound(l.get('text', ''), True)
    b = edge_sound(l.get('text', ''), False)
    if a:
        bits.append('starts: ' + a)
    if b:
        bits.append('ends: ' + b)
    return '; '.join(bits) or '-'

NEAR_LINES = 4

def around(lines, chunk):
    # neighbouring lines, so a batch edge hides nothing
    first, last = chunk[0]['n'], chunk[-1]['n']
    ns = [x['n'] for x in lines]
    a, b = ns.index(first), ns.index(last)
    near = (lines[max(0, a - NEAR_LINES):a]
            + lines[b + 1:b + 1 + NEAR_LINES])
    if not near:
        return ''
    return ('Neighbouring lines, for context only: do '
            'NOT translate or return them. Keep "you" '
            'singular or plural consistently with them.\n'
            + '\n'.join('%d | %s | %s' % (
                x['n'], x.get('who', ''), x['text'])
                for x in near)
            + '\nThe lines to work on:\n')

def translate_variant(job, rp, t_all, made, variant):
    import hashlib
    proj = job['project']
    pid = 'translate.%s.v1' % (
        variant if variant == 'context'
        else 'plain')
    if variant == 'natural':
        pid = 'translate.natural.v10'
    ctxfmt = variant in ('context', 'natural')
    ctx = job.get('ctx') or []
    page_ctx = bool(ctx)
    if not ctx and made:
        ctx = [{'n': i + 1, 'who': l.get('who', ''),
                'start': l['start'], 'end': l['end'],
                'text': l['text'],
                'marks': l.get('marks', [])}
               for i, l in enumerate(made)]
    need_n = job.get('need')
    whole = [l for l in ctx if l.get('text')]
    src = []
    for l in ctx:
        if not l.get('text'):
            continue
        if page_ctx and need_n is not None \
                and l['n'] not in need_n:
            continue
        src.append({
            'n': l['n'], 'who': l.get('who', ''),
            'slot': round(float(l['end'])
                          - float(l['start']), 2),
            'text': l['text'],
            'ctx': context_of(l)
            if ctxfmt else ''})
    cf = P + proj + '_translation.json'
    cache = read_json(cf) or {}

    def key(x):
        return hashlib.sha1((
            pid + '|' + x['text'] + '|' + x['ctx']
        ).encode('utf-8')).hexdigest()[:12]

    todo = [x for x in src if key(x) not in cache]
    print('prompt:', pid, '(', PROMPT_STATUS, ')')
    print('lines to translate:', len(todo),
          '| already translated:',
          len(src) - len(todo))
    mdl = 'saved'
    for a in range(0, len(todo), 8):
        chunk = todo[a:a + 8]
        STATE['state'] = 'working'
        STATE['step'] = 'translate'
        msg = ('asking Gemini to translate '
               + str(len(chunk)) + ' lines into '
               'Basque (text only)')
        print('translate |', msg)
        write_json(rp, {
            'status': 'working',
            'job_id': job['job_id'],
            'run': RUN_ID, 'step': 'translate',
            'message': msg,
            'elapsed_s': round(time.time() - t_all)})
        if variant == 'natural':
            rows = '\n'.join(
                '%d | %s | %s | %s' % (
                    x['n'], x['who'],
                    x['ctx'], x['text'])
                for x in chunk)
        elif ctxfmt:
            rows = '\n'.join(
                '%d | %s | %d | %.1f | %s | %s' % (
                    x['n'], x['who'],
                    max(5, int(round(
                        14.3 * x['slot']))),
                    x['slot'], x['ctx'], x['text'])
                for x in chunk)
        else:
            rows = '\n'.join(
                '%d | %s | %d | %s' % (
                    x['n'], x['who'],
                    max(5, int(round(
                        14.3 * x['slot']))),
                    x['text'])
                for x in chunk)
        head = PROMPTS[pid]
        if '{VIDEO}' in head:
            vt = str(job.get('title') or '').strip()
            vg = str(job.get('genre') or '').strip()
            vid = ('The video: ' + vt
                   + (' (' + vg + ')' if vg else '')
                   + '. ') if vt else ''
            head = head.replace('{VIDEO}', vid)
        ans, mdl = gem_json(
            head + around(whole, chunk) + rows, None)
        by = {x['n']: x for x in chunk}
        for o in ans:
            try:
                x = by.get(int(o['n']))
            except Exception:
                continue
            if x and str(o.get('basque', '')).strip():
                cache[key(x)] = ' '.join(
                    str(o['basque']).split())
        write_json(cf, cache)
    res = [{'n': x['n'],
            'basque': cache.get(key(x), '')}
           for x in src]
    miss = [r['n'] for r in res if not r['basque']]
    print('====== TRANSLATION ======')
    for x, r in zip(src, res):
        print('%d) EN: %s' % (x['n'], x['text']))
        if x['ctx'] and x['ctx'] != '-':
            print('   context:', x['ctx'])
        print('   EU: %s' % (r['basque'] or '(none)'))
    return {'translation': res, 'tr_model': mdl,
            'tr_missing': miss, 'tr_prompt': pid,
            'src': src}

def edge_basque(text, first):
    import unicodedata
    ls = [c for c in unicodedata.normalize(
        'NFD', str(text).lower()) if c.isalpha()]
    if not ls:
        return ''
    c = ls[0] if first else ls[-1]
    if c in 'pbm':
        return 'lips closing'
    if c in 'fv':
        return 'teeth on lip'
    if c == 'o':
        return 'open O'
    return ''

PROOF = (
    'You proofread Basque dubbing lines against '
    'the English. Columns: n | speaker | English '
    '| Basque. Fix spelling, grammar, verb '
    'person and tense, wrong meaning, repeated '
    'or missing words. '
    'Use the neighbouring lines as context. '
    'Every line must keep ALL the English '
    'meaning; never shorten it. If a line is '
    'already correct, return it unchanged. '
    'Answer ONLY with a JSON list of objects, '
    'one per line, with the keys n and basque. '
    'Remove anything that is not in the English '
    '(fillers, tags, exclamations) and add none.\n')

def proofread(job, rp, t_all, src, res):
    import hashlib
    cf = P + job['project'] + '_translation.json'
    cache = read_json(cf) or {}
    eng = {x['n']: x for x in src}

    def key(r):
        return 'proof7.' + hashlib.sha1((
            eng[r['n']]['text'] + '|' + r['basque']
        ).encode('utf-8')).hexdigest()[:12]

    todo = [r for r in res
            if r['basque'] and key(r) not in cache]
    for a in range(0, len(todo), 8):
        chunk = todo[a:a + 8]
        msg = 'proofreading %d lines' % len(chunk)
        print('proofread |', msg)
        write_json(rp, {
            'status': 'working',
            'job_id': job['job_id'],
            'run': RUN_ID, 'step': 'proofread',
            'message': msg,
            'elapsed_s': round(time.time() - t_all)})
        rows = '\n'.join(
            '%d | %s | %s | %s' % (
                r['n'], eng[r['n']]['who'],
                eng[r['n']]['text'], r['basque'])
            for r in chunk)
        try:
            ans, _ = gem_json(
                PROOF + CHECK_ONLY + FILLERS + around(src, chunk) + rows, None,
                ('gemini-3.8-flash',))
            got = {int(o['n']): ' '.join(
                str(o['basque']).split())
                for o in ans}
        except Exception as e:
            print('proofread | not done:',
                  str(e)[:200])
            continue
        for r in chunk:
            if got.get(r['n']):
                cache[key(r)] = got[r['n']]
        write_json(cf, cache)
    unchecked = []
    print('====== PROOFREADING ======')
    for r in res:
        if not r['basque']:
            continue
        new = cache.get(key(r))
        if new is None:
            unchecked.append(r['n'])
        elif new != r['basque']:
            print('%d) was: %s' % (r['n'], r['basque']))
            print('    now: %s' % new)
            r['basque'] = new
    print('NOT checked (run again later):',
          unchecked or 'none')
    return unchecked

def run_translate(job, rp, t_all, made):
    pv = job.get('prompt') or 'plain'
    variants = (['context', 'plain'] if pv == 'both'
                else [pv])
    outs = {}
    for v in variants:
        outs[v] = translate_variant(
            job, rp, t_all, made, v)
    main = dict(outs[variants[0]])
    src = main.pop('src')
    main['tr_unchecked'] = proofread(
        job, rp, t_all, src, main['translation'])
    if len(variants) > 1:
        alt = dict(outs['plain'])
        alt.pop('src')
        main['translation_alt'] = alt['translation']
        main['tr_prompt_alt'] = alt['tr_prompt']
    if True:
        cmp_ = {}
        for v in variants:
            over = []
            by = {r['n']: r['basque']
                  for r in outs[v]['translation']}
            ok = tot = eh = et = 0
            ratio = []
            for x in src:
                eu = by.get(x['n'], '')
                bud = max(5, int(round(
                    14.3 * x['slot'])))
                if not eu:
                    continue
                tot += 1
                ok += len(eu) <= bud
                if len(eu) > bud:
                    over.append(x['n'])
                ratio.append(len(eu) / bud)
                for first in (True, False):
                    e = edge_sound(x['text'], first)
                    if e:
                        et += 1
                        eh += (edge_basque(
                            eu, first) == e)
            cmp_[v] = {
                'lines': tot,
                'within_budget': ok,
                'mean_length_vs_budget': round(
                    sum(ratio) / max(1, len(ratio)),
                    2),
                'mouth_edges_matched': '%d of %d'
                % (eh, et),
                'over_budget_lines': over}
        main['tr_compare'] = cmp_
        print('====== COMPARISON (measured) ======')
        for v, c in cmp_.items():
            print(v, c)
    return main

SPENT = set()

def tts_models(key):
    import requests
    out = ['gemini-3.8-flash-tts']
    try:
        r = requests.get(API.rstrip('/') + '?pageSize=200',
                         headers={'x-goog-api-key': key},
                         timeout=60)
        names = [m['name'].split('/')[-1]
                 for m in r.json()['models']]
        out += [n for n in names if '3.8' in n
                and 'lite' in n and 'tts' in n][:1]
    except Exception as e:
        print('   model list not read:', type(e).__name__)
    return out

def tts(text, voice, path, tone=''):
    import requests, base64, wave
    from google.colab import userdata
    key = api_key()
    part = {'text': text}
    if tone:
        part['speechMetadata'] = {'style': tone}
    body = {'contents': [{'parts': [part]}],
            'generationConfig': {
                'responseModalities': ['AUDIO'],
                'speechConfig': {
                    'languageCode': 'eu-ES',
                    'voiceConfig': {
                        'prebuiltVoiceConfig': {
                            'voiceName': voice}}}}}
    last = 'no voice model left today'
    for mdl in tts_models(key):
        if mdl in SPENT:
            continue
        for k in range(3):
            try:
                r = requests.post(
                    API + mdl + ':generateContent',
                    headers={'x-goog-api-key': key},
                    json=body, timeout=120)
                if r.status_code == 200:
                    d = r.json()['candidates'][0]['content'][
                        'parts'][0]['inlineData']['data']
                    with wave.open(path, 'wb') as w:
                        w.setnchannels(1)
                        w.setsampwidth(2)
                        w.setframerate(24000)
                        w.writeframes(base64.b64decode(d))
                    print('   made by', mdl)
                    return ''
                last = '%d %s' % (r.status_code, r.text[:900])
                sc = body['generationConfig']['speechConfig']
                if r.status_code == 400 and 'languageCode' in sc \
                        and 'language' in r.text.lower():
                    print('   WARNING: eu-ES refused, voice '
                          'made without it:', last[:300])
                    del sc['languageCode']
                    continue
                if (r.status_code == 400 and 'speechMetadata' in part
                        and ('metadata' in r.text.lower()
                             or 'style' in r.text.lower())):
                    print('   WARNING: tone note refused:', last[:300])
                    del part['speechMetadata']
                    continue
                # only a used-up DAILY quota changes the model
                if r.status_code == 429 and 'PerDay' in r.text:
                    SPENT.add(mdl)
                    print('   daily quota used up:', mdl, last[:900])
                    break
            except Exception as e:
                last = type(e).__name__
            print('   voice attempt failed:', last[:900])
            if k < 2:
                time.sleep(65 if last.startswith('429') else 30)
        if mdl not in SPENT:
            return last   # other errors never change model
    return last

def clean_wav(path):
    # Gemini returns a whole WAV file: keep only its sound
    import wave, struct
    with wave.open(path) as w:
        d = w.readframes(w.getnframes())
    if d[:4] != b'RIFF':
        return
    p = 12
    while p + 8 <= len(d):
        n = struct.unpack('<I', d[p + 4:p + 8])[0]
        if d[p:p + 4] == b'data':
            with wave.open(path, 'wb') as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(24000)
                w.writeframes(d[p + 8:p + 8 + n])
            return
        p += 8 + n + (n & 1)

LEAD = 'Hau euskaraz esaten da.'

def is_short(say):
    return len(say.split()) <= 2

def wav_name(folder, v, say, tone):
    import hashlib
    k = v + '|eu-ES|' + say + '|' + tone
    if is_short(say):
        k += '|lead'
    return folder + hashlib.sha1(k.encode()).hexdigest()[:12] + '.wav'

def cut_lead(path):
    # keep only what follows the longest inner pause
    import wave
    import numpy as np
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), '<i2')
    h = 480  # 20 ms at 24000 Hz
    lv = np.array([np.sqrt(np.mean(a[i:i + h].astype(float) ** 2))
                   for i in range(0, len(a) - h + 1, h)])
    if not len(lv):
        return False
    loud = np.nonzero(lv > lv.max() * 0.018)[0]
    gaps = [(q - p, q) for p, q in zip(loud[:-1], loud[1:])
            if q - p > 15]
    if not gaps:
        return False
    q = max(gaps)[1]
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(a[max(0, q - 3) * h:].tobytes())
    return True

MATCH = 0.6  # untested limit

def heard_words(path):
    import librosa
    segs, _ = whisper(
        librosa.load(path, sr=16000, mono=True)[0],
        language='eu', beam_size=5,
        word_timestamps=True,
        condition_on_previous_text=False)
    return [(w.word, w.start) for q in segs
            for w in (q.words or [])]

def like(a, b):
    import difflib
    return difflib.SequenceMatcher(
        None, norm(a), norm(b), autojunk=False).ratio()

def cut_before(path, t):
    import wave
    with wave.open(path) as w:
        d = w.readframes(w.getnframes())
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(d[int(t * 24000) * 2:])

def checked(path, say):
    # listen back: drop sounds before the first word,
    # and score how much of the text is heard
    import re
    clean_wav(path)
    say = ' '.join(re.sub(r'<[^>]*>', ' ', say).split())
    hw = heard_words(path)
    if is_short(say):
        for i, (w, t) in enumerate(hw):
            if like(w, say.split()[0]) >= MATCH:
                if i and t > 0.15:
                    cut_before(path, t - 0.08)
                    print('   cut an extra sound before:', say)
                    hw = hw[i:]
                break
    return like(' '.join(w for w, _ in hw), say)

def voice_line(say, v, path, tone):
    style = ''  # tone notes off: odd pronunciation
    err = make_voice(say, v, path, style)
    if err:
        return err
    try:
        score = checked(path, say)
        if score >= MATCH:
            return ''
        print('   unclear voice (%.2f), making it again'
              % score, say)
        again = path + '.again'
        if not make_voice(say, v, again,
                          ''):
            score2 = checked(again, say)
            if score2 > score:
                os.replace(again, path)
                score = score2
            else:
                os.remove(again)
        if score < MATCH:
            print('   CHECK BY EAR:', say)
    except Exception as e:
        print('   voice not checked:', str(e)[:200])
    return ''

def make_voice(say, v, path, tone):
    if is_short(say):
        tmp = path + '.tmp'
        err = tts(LEAD + ' <long pause> ' + say, v, tmp, tone)
        if err:
            return err
        clean_wav(tmp)
        if cut_lead(tmp):
            os.replace(tmp, path)
            return ''
        os.remove(tmp)
        print('   no pause found, word voiced alone:', say)
    return tts(say, v, path, tone)

def spoken(text, opt):
    # only the copy sent to the voice is respelled
    import re
    # marks in (brackets) are never read aloud
    text = re.sub(r'\([^)]*\)', '', text).strip()
    for row in str(opt.get('say') or '').splitlines():
        if '=' not in row:
            continue
        a, b = [p.strip() for p in row.split('=', 1)]
        if a and b:
            text = re.sub(
                r'(?<!\w)' + re.escape(a) + r'(?!\w)',
                lambda m: b, text, flags=re.I)
    if opt.get('jy', True):
        parts = re.split(r'(/[^/]+/)', text)
        text = ''.join(
            p if re.fullmatch(r'/[^/]+/', p)
            else p.replace('j', 'y').replace('J', 'Y')
            for p in parts)
    return text

FAST = 1.25
PAST = 0.5  # chosen after seeing clipB

def shorter(proj, L, i):
    # whole-meaning versions written from the English
    import hashlib
    x = L[i]
    cf = P + proj + '_translation.json'
    cache = read_json(cf) or {}
    k = 'short5.' + hashlib.sha1((
        x['text'] + '|' + x['eu']).encode()).hexdigest()[:12]
    if k not in cache:
        near = ' / '.join(
            y.get('text', '') for y in L[max(0, i - 2):i + 3])
        try:
            ans, _ = gem_json(
                'Write three different translations into '
                'natural, correct spoken Basque of ONE film '
                'line, for dubbing. The line is too long for '
                'its time, so each must be SHORT: keep the '
                'point of the line, not every word, use the '
                'everyday expression instead of a '
                'word-for-word version, and leave out words '
                'that add nothing. Complete, natural '
                'sentences; add no fillers or tags. '
                'Neighbouring lines, for context '
                'only: ' + near + '\n' + FILLERS
                + 'The line: ' + x['text']
                + '\nAnswer ONLY with a JSON list of three '
                'strings.', None)
            cache[k] = [' '.join(str(a).split())
                        for a in ans if str(a).strip()]
            write_json(cf, cache)
        except Exception as e:
            print('shorter version not made:', str(e)[:200])
            return ''
    best = min(cache[k], key=lambda t: len(norm(t)),
               default='')
    return best if best and len(norm(best)) < len(
        norm(x['eu'])) else ''

# shared pace: close lines of one speaker share their time
GROUP_MAX = 4  # lines that may share their pace
# pause kept between lines, seconds; chosen after clipA5
GAPS = (0.3, 0.15, 0.05)

def syllables(t):
    import re
    return max(1, len(re.findall(
        r'[aeo][iu]|ui|[aeiou]', t.lower())))

PAUSE_S = 1.0  # as the pause mark: 1 s or more
TAIL = 0.2  # how far a voice may run into such a pause
HARD = 2.0  # most speed-up in a group
GAIN = 0.2  # sharing above FAST must save this much

def pause_end(L, i):
    # the latest end of line i, if a real pause follows
    x = L[i]
    if (i + 1 < len(L) and x.get('shot') != 'N'
            and L[i + 1]['start'] - x['end'] >= PAUSE_S):
        return x['end'] + TAIL
    return None

def shorten_for_pauses(proj, L, secs, new, voice_of):
    # machine text only: shorter wording before speeding up
    for j in range(len(L)):
        stop = pause_end(L, j)
        if stop is None:
            continue
        i = j
        while (i > 0 and j - i + 1 < GROUP_MAX
               and not L[i].get('hand')
               and L[i - 1].get('who') == L[i].get('who')
               and L[i]['card'] - L[i - 1]['end'] < JOIN_GAP):
            i -= 1
        room = stop - L[i]['start'] - GAPS[-1] * (j - i)
        if sum(secs[i:j + 1]) <= room * FAST:
            continue
        for k in range(i, j + 1):
            if L[k]['n'] in new:
                secs[k] = voice_of(k, secs[k])

def group_at(L, i, secs, keep, total_s):
    # the group from line i that needs the least speed:
    # three lines, then two; four only if clearly calmer
    best = None
    for size in (3, 2, 4):
        g = L[i:i + size]
        if len(g) < size:
            continue
        if any((b.get('hand') and b.get('part') != 1)
               or b.get('who') != a.get('who')
               or b['card'] - a['end'] >= JOIN_GAP
               for a, b in zip(g, g[1:])):
            continue
        t0, last = g[0]['start'], g[-1]
        nxt = (L[i + size].get('slot', L[i + size]['start'])
               if i + size < len(L) else total_s)
        if any(t0 < k['start'] < last['end'] - 0.05
               for k in keep):
            continue  # a kept sound between the lines
        # a later sound only ends the group's room sooner
        nxt = min([nxt] + [k['start'] for k in keep
                           if k['start'] >= last['end'] - 0.05])
        stop = pause_end(L, i + size - 1)
        if stop is not None:
            nxt = min(nxt, stop)
        end = nxt
        if last['shot'] != 'N':
            end = min(nxt, last['end'] + PAST)
        own = secs[i:i + size]

        def ends(f, gap):
            # where the group ends: a line never starts
            # before its own time, and a pause is kept
            t = t0
            for j, x in enumerate(g):
                at = t0 if j == 0 else max(x['start'], t + gap)
                t = at + own[j] / f[j]
            return t

        cap = FAST
        for gap in GAPS:
            soonest = ends([FAST] * size, gap)
            if soonest <= nxt - (gap if stop is None else 0):
                break
        else:
            # the fastest any of them would go on its own
            worst = max(
                own[j] / max((g[j + 1]['start'] if j + 1 < size
                              else nxt) - x['start'],
                             x['end'] - x['start'], 0.3)
                for j, x in enumerate(g))
            top = HARD if stop is not None else min(
                HARD, worst - GAIN)
            edge = nxt if stop is not None else nxt - gap
            if top <= FAST or ends([top] * size, gap) > edge:
                continue  # too long together: old method
            low, cap = FAST, top
            for _ in range(40):
                mid = (low + cap) / 2
                if ends([mid] * size, gap) > edge:
                    low = mid
                else:
                    cap = mid
            soonest = ends([cap] * size, gap)
        if stop is None:
            limit = min(nxt - gap, max(end, soonest))
        else:
            limit = nxt  # the pause is kept
        need_fast = False
        for j, x in enumerate(g):
            after = (g[j + 1]['start'] if j + 1 < size
                     else nxt)
            avail = max(after - x['start'],
                        x['end'] - x['start'], 0.3)
            need_fast = need_fast or own[j] / avail > FAST
        if not need_fast:
            continue  # all fit where they are
        n = [syllables(x['say']) for x in g]

        # one pace for all, but no line over FAST
        def at_pace(r):
            return [min(max(o * r / k, 0.9), cap)
                    for o, k in zip(own, n)]
        low, high = 0.0, 1000.0
        for _ in range(60):
            mid = (low + high) / 2
            if ends(at_pace(mid), gap) > limit:
                low = mid
            else:
                high = mid
        f = at_pace(high)
        if best is None or max(f) < max(best[0]) - 0.05:
            best = (f, gap)
    return best

def match_loudness(mix, orig_path, SR):
    # the dub as loud as the original, peaks limited
    import numpy as np
    need('pyloudnorm', 'pyloudnorm')
    need('soundfile', 'soundfile')
    import pyloudnorm, soundfile
    from scipy.ndimage import maximum_filter1d
    from scipy.ndimage import uniform_filter1d
    og, rate = soundfile.read(orig_path, dtype='float32')
    meter = pyloudnorm.Meter(SR)
    target = pyloudnorm.Meter(rate).integrated_loudness(og)
    now = meter.integrated_loudness(mix)
    if not (np.isfinite(target) and np.isfinite(now)):
        print('loudness not matched: a silent file')
        return mix
    mix = mix * 10 ** ((target - now) / 20)
    w = SR // 100
    env = maximum_filter1d(np.abs(mix).max(axis=1), w * 2 + 1)
    red = np.minimum(1.0, 0.89 / np.maximum(env, 1e-9))
    mix = (mix * uniform_filter1d(red, w * 2 + 1)[:, None])
    print('loudness: original %.1f | dub was %.1f, now %.1f LUFS'
          % (target, now, meter.integrated_loudness(mix)))
    return mix.astype(np.float32)

SOUNDS_PROMPT = (
    'Listen to this video. List every sound that the '
    'people make WITHOUT words and that a dubbed '
    'version should keep: laughs, sighs, gasps, '
    'coughs, sneezes, cries, screams. Do NOT list '
    'words, hesitation fillers, breaths, music or '
    'noises of things. Give times in SECONDS from the '
    'start with two decimals. Answer ONLY with a JSON '
    'list of objects with the keys start, end and '
    'kind; an empty list if there are none.')

def find_sounds(job, rp, t_all):
    # laughs and other sounds without words
    proj = job['project']
    vp = B + 'clips/' + job['video']['name']
    cf = P + proj + '_sounds.json'
    sig = os.path.getsize(vp)
    d = read_json(cf)
    if d and d.get('sig') == sig:
        return d['sounds']
    msg = 'listening for laughs and other sounds'
    print('sounds |', msg)
    write_json(rp, {
        'status': 'working', 'job_id': job['job_id'],
        'run': RUN_ID, 'step': 'sounds', 'message': msg,
        'elapsed_s': round(time.time() - t_all)})
    try:
        ans, _ = gem_json(SOUNDS_PROMPT, vp)
        out = [{'start': float(o['start']),
                'end': float(o['end']),
                'kind': str(o.get('kind', ''))[:30]}
               for o in ans]
    except Exception as e:
        print('sounds not checked:', str(e)[:200])
        return []
    write_json(cf, {'sig': sig, 'sounds': out})
    return out

def quietest(voice, SR, a, b):
    # the quietest moment between two times
    import numpy as np
    w = SR // 20
    best, at = None, max(0.0, a)
    t = max(0.0, a)
    while t <= b and int(t * SR) + w <= len(voice):
        p = voice[int(t * SR):int(t * SR) + w]
        v = float(np.mean(p * p))
        if best is None or v < best:
            best, at = v, t + 0.025
        t += 0.05
    return at

QUIET_DB = 10  # chosen after clipA's gasp and laugh

def levels(x, SR):
    # loudness of every 50 ms piece, in dB
    import numpy as np
    w = SR // 20
    n = len(x) // w
    p = x[:n * w].reshape(n, w).astype(float)
    return 10 * np.log10((p * p).mean(axis=1) + 1e-12)

def place_sounds(found, L, keep, voice, SR):
    import numpy as np
    speech = np.percentile(levels(voice, SR), 90)
    # which sounds to keep, and lines that must wait
    out = []
    for k in found:
        a, b = k['start'], k['end']
        if not 0 <= a < b <= a + 10:
            continue
        a = quietest(voice, SR, a - 0.4, a)
        b = quietest(voice, SR, b, b + 0.5)
        name = '%s %.2f-%.2f' % (k['kind'], a, b)
        if any(a < q['end'] and b > q['start'] for q in keep):
            continue   # already kept by a sound line
        lv = levels(voice[int(a * SR):int(b * SR)], SR)
        if not len(lv) or lv.max() < speech - QUIET_DB:
            print('sound too quiet to hear, NOT kept:', name)
            continue
        hit = [x for x in L
               if a < x['end'] - 0.2 and b > x['start']]
        late = [x for x in hit
                if a >= x['start'] + (x['end'] - x['start']) / 3]
        if late or any(x.get('hand') or b > x['end'] - 0.3
                       for x in hit):
            print('sound inside a line, NOT kept:', name)
            continue
        for x in hit:
            print('line %d waits for the %s: starts %.2f'
                  % (x['n'], k['kind'], b))
            x['start'] = b
        out.append({'start': a, 'end': b})
        print('original sound kept:', name)
    return out

INNER_S = 0.5  # pause inside a line; chosen after clipA

def split_at_pauses(proj, L):
    # voice a line in two parts when the speaker stops in it
    import re
    wf = B + 'scripts/' + proj + '_words.csv'
    if not os.path.exists(wf):
        return L
    with open(wf, encoding='utf-8-sig') as f:
        W = sorted((float(r['start']), float(r['end']))
                   for r in csv.DictReader(f) if norm(r['word']))
    out = []
    for x in L:
        ws = [w for w in W if w[0] >= x['start'] - 0.1
              and w[1] <= x['end'] + 0.1]
        gaps = [(ws[j][0] - ws[j - 1][1], j)
                for j in range(3, len(ws) - 2)]
        g, j = max(gaps, default=(0, 0))
        eu = x['eu']
        cuts = []
        if g >= INNER_S:
            for m in re.finditer(r'[,.;:?!]+\s+', eu):
                a, b = eu[:m.end()].strip(), eu[m.end():].strip()
                off = abs(m.end() / len(eu) - j / len(ws))
                if len(a.split()) > 1 and len(b.split()) > 1 \
                        and off <= 0.2:
                    cuts.append((off, a, b))
        if not cuts:
            out.append(x)
            continue
        _, a, b = min(cuts)
        print('line %d has a %.2f s pause: voiced in two parts'
              % (x['n'], g))
        out.append(dict(x, eu=a, full=eu, part=1,
                        end=ws[j - 1][1]))
        out.append(dict(x, eu=b, full=eu, part=2,
                        start=ws[j][0], hand=True))
    return out

# a line that opens haltingly; limits chosen after clipA
HES_QUIET = 12  # dB under the speech level = silence
HES_GAP = 0.15  # shortest pause that counts

AUX = set(('naiz haiz da gara zara zarete dira nintzen zen '
           'ginen zinen ziren dut duk dun du dugu duzu duzue '
           'dute nuen zuen genuen zenuen zuten ditut ditu '
           'ditugu dituzu dituzte zait zaizu zaio').split())

def units(words):
    # a verb and its auxiliary stay together
    out = []
    for w in words:
        if out and norm(w) in AUX:
            out[-1] += ' ' + w
        else:
            out.append(w)
    return out

def split_hesitation(proj, L, sounds):
    # "and... I... want to": one word on each short burst,
    # the rest when the speaker starts to flow
    import numpy as np
    raw = subprocess.run(
        ['ffmpeg', '-v', 'error', '-i',
         B + 'audio/%s/voice.wav' % proj, '-ac', '1',
         '-ar', '16000', '-f', 'f32le', '-'],
        capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32)
    h = 320  # 20 ms
    p = a[:len(a) // h * h].reshape(-1, h).astype(float)
    lv = 10 * np.log10((p * p).mean(axis=1) + 1e-12)
    loud = lv > np.percentile(lv, 90) - HES_QUIET
    out = []
    for x in L:
        words = units(x['eu'].split())
        s0, e0 = x['start'], x['end']
        if x.get('part') or x.get('hand') or len(x['eu'].split()) < 4 \
                or any(k['start'] < s0 + 2 and k['end'] > s0 - 0.3
                       for k in sounds):
            out.append(x)
            continue
        runs = []
        for i in range(max(0, int((s0 - 0.1) * 50)),
                       min(len(loud), int(e0 * 50))):
            if not loud[i]:
                continue
            t = i / 50
            if runs and t - runs[-1][1] < HES_GAP:
                runs[-1][1] = t + 0.02
            else:
                runs.append([t, t + 0.02])
        runs = [r for r in runs if r[1] - r[0] >= 0.1]
        k = next((i for i, r in enumerate(runs)
                  if r[1] - r[0] >= 1.0), 0)
        if not (1 <= k <= 2
                and len(words) > k
                and all(r[1] - r[0] <= 0.8 for r in runs[:k])
                and runs[0][0] <= s0 + 1.0
                and runs[k][0] - runs[0][0] >= 1.0):
            out.append(x)
            continue
        print('line %d opens haltingly: flows from %.2f'
              % (x['n'], runs[k][0]))
        for i in range(k):
            out.append(dict(
                x, eu=words[i].rstrip('.,;:!?') + '...',
                full=x['eu'], part=i + 1, hand=True,
                start=runs[i][0], end=runs[i][1]))
        out.append(dict(
            x, eu=' '.join(words[k:]), full=x['eu'],
            part=k + 1, hand=True, start=runs[k][0]))
    return out

def run_voices(job, rp, t_all, translated, made=None):
    import hashlib, subprocess
    import numpy as np
    proj = job['project']
    new = {x['n']: x['basque'] for x in translated or []}
    L = []
    ctx = job.get('ctx') or [
        dict(l, n=i + 1) for i, l in enumerate(made or [])]
    for x in ctx:
        eu = new.get(x['n']) or x.get('eu')
        if eu and spoken(eu, {'jy': False}):
            L.append(dict(x, eu=eu))
    L.sort(key=lambda x: x['start'])
    L = split_at_pauses(proj, L)
    L = split_hesitation(proj, L, find_sounds(job, rp, t_all))
    folder = B + 'audio/%s/tts/' % proj
    os.makedirs(folder, exist_ok=True)
    pool = {'M': ['Charon', 'Puck', 'Orus', 'Fenrir'],
            'W': ['Leda', 'Aoede', 'Zephyr', 'Kore']}
    opt = job.get('tts') or {}
    for g in pool:
        if opt.get(g):
            pool[g] = [opt[g]] + [
                v for v in pool[g] if v != opt[g]]
    # tone notes are kept with the lines, for later runs too
    saved = read_json(P + proj + '_lines.json') or {}
    tones = {l.get('text'): l.get('tone', '')
             for l in saved.get('lines', [])}
    shots = {l.get('text'): l.get('shot', '')
             for l in saved.get('lines', [])}
    for x in L:
        x['tone'] = tones.get(x.get('text'), '')
        x['shot'] = shots.get(x.get('text'), '')
    voices = {}
    for x in L:
        who = x.get('who') or 'P1'
        if who not in voices:
            g = 'W' if x.get('gen') == 'W' else 'M'
            used = sum(v in pool[g] for v in voices.values())
            voices[who] = pool[g][used % 4]
    print('voices:', voices)
    missing = []
    for i, x in enumerate(L):
        v = voices[x.get('who') or 'P1']
        x['say'] = spoken(x['eu'], opt)
        x['wav'] = wav_name(folder, v, x['say'], x['tone'])
        if os.path.exists(x['wav']):
            continue
        msg = 'voice %d of %d' % (i + 1, len(L))
        print(msg)
        if x['say'] != x['eu']:
            print('   sent as:', x['say'])
        write_json(rp, {
            'status': 'working', 'job_id': job['job_id'],
            'run': RUN_ID, 'step': 'voices', 'message': msg,
            'elapsed_s': round(time.time() - t_all)})
        err = voice_line(x['say'], v, x['wav'], x['tone'])
        if err:
            missing = [y['n'] for y in L[i:]
                       if not os.path.exists(
                           y.get('wav', ''))]
            print('voices stopped:', err)
            print('lines still without voice:', missing)
            return {'voices_missing': missing,
                    'voices_why': err[:900]}

    def pcm(path, rate, ch, filt='anull'):
        raw = subprocess.run(
            ['ffmpeg', '-v', 'error', '-i', path, '-af', filt,
             '-ar', str(rate), '-ac', str(ch), '-f', 'f32le', '-'],
            capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32).reshape(-1, ch)

    check_stop(rp, job['job_id'])
    SR = 44100
    mix = pcm(B + 'audio/%s/background.wav' % proj, SR, 2).copy()
    trim = ('silenceremove=start_periods=1:'
            'start_threshold=-45dB,areverse,')
    trim = trim + trim.rstrip(',')
    orig = pcm(B + 'audio/%s/voice.wav' % proj, SR, 1)[:, 0]
    W = SR // 50

    def loud(t):
        f = orig[int(t * SR):int(t * SR) + W]
        return len(f) and float(np.sqrt(np.mean(f * f))) > 0.01

    moved = []
    for x in L:
        x['card'] = x['start']
        clean_wav(x['wav'])
        if x.get('hand'):
            continue   # a time set by hand never moves
        # never start before the original speaker does
        t = x['start']
        while t < x['start'] + 3 and t < x['end'] \
                and not loud(t):
            t += 0.02
        if x['start'] + 0.1 < t < min(x['start'] + 3,
                                      x['end']):
            if t - x['start'] > 1.5:
                # the line before keeps the room it had
                x['slot'] = x['start']
            moved.append('line %d +%.2f s' % (
                x['n'], t - x['start']))
            x['start'] = t
    # a start more than a second before any real speech
    def speech(t):
        g = orig[int(t * SR):int(t * SR) + SR // 4]
        return len(g) and float(np.sqrt(np.mean(g * g))) > 0.02

    for x in L:
        if x.get('hand'):
            continue
        t = x['start']
        while t < x['end'] - 0.25 and not speech(t):
            t += 0.02
        if 1.0 < t - x['start'] and speech(t):
            x.setdefault('slot', x['start'])
            moved.append('line %d +%.2f s more' % (
                x['n'], t - x['start']))
            x['start'] = t + 0.12
    print('start moved later:', moved or 'none')
    keep = job.get('keep') or []
    sounds = place_sounds(find_sounds(job, rp, t_all),
                          L, keep, orig, SR)
    fast = []
    clips = []   # each line's finished voice, for the page preview

    heard = {}   # line: its voice pieces, for the page preview

    def clip(n, eu, at, a):
        heard.setdefault(n, [eu, []])[1].append((at, a))

    def make_clips():
        import base64, io, wave
        for n, (eu, bits) in heard.items():
            at = min(t for t, _ in bits)
            size = max(int((t - at) * SR) + len(v) for t, v in bits)
            a = np.zeros(size, dtype=np.float32)
            for t, v in bits:
                p = int((t - at) * SR)
                a[p:p + len(v)] += v
            data = np.interp(
                np.arange(0, len(a), 2), np.arange(len(a)), a)
            b = io.BytesIO()
            with wave.open(b, 'wb') as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR // 2)
                w.writeframes((np.clip(data, -1, 1) * 32767)
                              .astype('<i2').tobytes())
            clips.append({
                'n': n, 'eu': eu, 'at': round(at, 3),
                'wav': base64.b64encode(b.getvalue()).decode()})

    secs = [len(pcm(x['wav'], SR, 1, trim)) / SR for x in L]
    plan = {}   # line index: speed, inside a group

    def shorten_line(k, old):
        x = L[k]
        if x.get('part'):
            return old
        alt = shorter(proj, L, k)
        if not alt:
            return old
        v = voices[x.get('who') or 'P1']
        say = spoken(alt, opt)
        wav = wav_name(folder, v, say, x['tone'])
        if not os.path.exists(wav) and voice_line(
                say, v, wav, x['tone']):
            return old
        clean_wav(wav)
        sec = len(pcm(wav, SR, 1, trim)) / SR
        if sec >= old:
            return old
        print('line %d shorter, to keep a pause: %s -> %s'
              % (x['n'], x['eu'], alt))
        x['eu'], x['wav'] = alt, wav
        for t in translated:
            if t['n'] == x['n']:
                t['basque'] = alt
        return sec

    shorten_for_pauses(proj, L, secs, new, shorten_line)
    cursor = 0.0
    for i, x in enumerate(L):
        check_stop(rp, job['job_id'])
        a = pcm(x['wav'], SR, 1, trim)
        if i not in plan:
            g = group_at(L, i, secs, keep + sounds,
                         len(mix) / SR)
            if g:
                speeds, gap = g
                for j, v in enumerate(speeds):
                    plan[i + j] = (v, j, gap)
                print('shared pace: lines',
                      [y['n'] for y in L[i:i + len(speeds)]],
                      '| pause kept %.2f s' % gap)
        if i in plan:
            f, j, gap = plan[i]
            a = pcm(x['wav'], SR, 1, trim + ',atempo=%.3f' % f)
            at = (x['start'] if j == 0
                  else max(x['start'], cursor + gap))
            cursor = at + len(a) / SR
            if at - x['start'] > 0.005:
                print('   line %d starts %.2f s late'
                      % (x['n'], at - x['start']))
            if f > FAST:
                fast.append('line %d x%.2f' % (x['n'], f))
        else:
            at = x['start']
        if i not in plan:
            nxt = (L[i + 1].get('slot', L[i + 1]['start']) if i + 1 < len(L)
                   else len(mix) / SR)
            # end before a kept sound that comes after the line
            nxt = min([nxt] + [k['start'] for k in keep
                               if k['start'] >= x['end'] - 0.05]
                      + [k['start'] for k in sounds
                         if k['start'] >= x['start'] + 0.3])
            stop = pause_end(L, i)
            if stop is not None:
                nxt = min(nxt, stop)
            room = max(nxt - x['start'],
                       x['end'] - x['start'], 0.3)
            avail = room
            if x['shot'] != 'N':
                room = min(room, max(x['end'] - x['start'], 0.3) + PAST)
            f = len(a) / SR / room
            # only text written by this run: never yours
            if len(a) / SR / avail > FAST and x['n'] in new \
                    and not x.get('part'):
                alt = shorter(proj, L, i)
                if alt:
                    v = voices[x.get('who') or 'P1']
                    say = spoken(alt, opt)
                    wav = wav_name(folder, v, say, x['tone'])
                    if os.path.exists(wav) or not voice_line(
                            say, v, wav, x['tone']):
                        clean_wav(wav)
                        a2 = pcm(wav, SR, 1, trim)
                        if len(a2) < len(a):
                            print('line %d shorter version: %s -> %s'
                                  % (x['n'], x['eu'], alt))
                            x['eu'], x['wav'], a = alt, wav, a2
                            for t in translated:
                                if t['n'] == x['n']:
                                    t['basque'] = alt
                            f = len(a) / SR / room
            # never faster than FAST just to fit the mouth,
            # but never into the next line
            f = min(f, max(FAST, len(a) / SR / avail))
            if f > 1.01:
                chain, r = [], f
                while r > 2:
                    chain.append('atempo=2.0')
                    r /= 2
                chain.append('atempo=%.3f' % r)
                try:
                    a = pcm(x['wav'], SR, 1,
                            trim + ',' + ','.join(chain))
                except subprocess.CalledProcessError:
                    print('rubberband not available, using atempo')
                    a = pcm(x['wav'], SR, 1,
                            trim + ',atempo=%.3f' % min(f, 2.0))
            if f > 1.25:
                fast.append('line %d x%.2f' % (x['n'], f))
        print('line %d at %.2f, speed x%.2f' % (
            x['n'], at, f if i in plan else max(f, 1.0)))
        p = int(at * SR)
        n = max(0, min(len(a), len(mix) - p))
        a = a[:n].copy()
        k = min(n // 2, SR // 100)
        if k:
            ramp = np.linspace(0, 1, k)[:, None]
            a[:k] *= ramp
            a[-k:] *= ramp[::-1]
        mix[p:p + n] += a * 0.9
        if n:
            clip(x['n'], x.get('full', x['eu']), at, a[:, 0] * 0.9)
    for k in sounds:
        p = int(k['start'] * SR)
        a = orig[p:int(k['end'] * SR)]
        a = a[:max(0, len(mix) - p)].copy()
        f = min(len(a) // 2, int(SR * 0.03))
        if f:
            a[:f] *= np.linspace(0, 1, f)
            a[-f:] *= np.linspace(1, 0, f)
        mix[p:p + len(a)] += a[:, None]
    for k in keep:
        p = int(k['start'] * SR)
        a = orig[p:int(k['end'] * SR)]
        a = a[:max(0, len(mix) - p)].copy()
        f = min(len(a) // 2, int(SR * 0.03))
        if f:
            a[:f] *= np.linspace(0, 1, f)
            a[-f:] *= np.linspace(1, 0, f)
        mix[p:p + len(a)] += a[:, None]
        if len(a):
            clip(k['n'], '', k['start'], a)
        print('original sound kept: line', k['n'])
    check_stop(rp, job['job_id'])
    mix = match_loudness(mix, B + 'audio/%s/original.wav' % proj, SR)
    os.makedirs(B + 'output', exist_ok=True)
    out = 'output/%s_dubbed.mp4' % proj
    subprocess.run(
        ['ffmpeg', '-v', 'error', '-y', '-f', 'f32le',
         '-ar', str(SR), '-ac', '2', '-i', '-',
         '-i', B + 'clips/' + job['video']['name'],
         '-map', '1:v:0', '-map', '0:a', '-c:v', 'copy',
         '-c:a', 'aac', B + out],
        input=np.clip(mix, -1, 1).tobytes(), check=True)
    subprocess.run(
        ['ffmpeg', '-v', 'error', '-y', '-i', B + out, '-vn',
         '-c:a', 'copy', B + 'output/%s_dub.m4a' % proj],
        check=True)
    make_clips()
    print('DUBBED VIDEO:', out)
    print('sped up a lot:', fast or 'none')
    starts = [{'n': x['n'], 'from': x['card'],
               'to': round(x['start'], 3)} for x in L
              if abs(x['start'] - x['card']) > 0.005
              and x.get('part', 1) == 1]
    res = {'dub': out, 'sped_up': fast, 'starts': starts,
           'clips': clips}
    # a copy of the dub goes back to the page, so it loads by itself
    m4a = B + 'output/%s_dub.m4a' % proj
    if os.path.getsize(m4a) < 8e6:
        import base64
        with open(m4a, 'rb') as f:
            res['dubdata'] = base64.b64encode(f.read()).decode()
    return res

class Tee:
    def __init__(self, *f):
        self.f = f

    def write(self, t):
        for x in self.f:
            x.write(t)
            x.flush()

    def flush(self):
        pass

def handle(job, rp):
    import contextlib
    path = P + str(job.get('project') or 'job') + '_log.txt'
    with open(path, 'a', encoding='utf-8') as f:
        with contextlib.redirect_stdout(Tee(sys.stdout, f)):
            print('=====', VERSION, time.strftime(
                '%Y-%m-%d %H:%M:%S'))
            out = handle_job(job, rp)
            print('=====', out.get('status'), out.get('why', ''))
    return out

def handle_job(job, rp):
    act = job.get('action')
    try:
        if act == 'hello':
            vn = (job.get('video') or {}).get(
                'name', '')
            vp = B + 'clips/' + vn
            out = {'status': 'done',
                   'job_id': job['job_id'],
                   'action': 'hello',
                   'notebook': VERSION,
                   'video_found': os.path.exists(vp),
                   'video_seconds':
                   video_seconds(vp)}
        elif act in ('prepare', 'run'):
            t_all = time.time()
            do = job.get('do') or ['prepare']
            out = {'status': 'done',
                   'job_id': job['job_id'],
                   'action': act,
                   'notebook': VERSION}
            made = None
            if 'prepare' in do:
                out.update(run_prepare(job, rp))
            check_stop(rp, job['job_id'])
            if 'lines' in do:
                r = run_lines(job, rp, t_all)
                out.update(r)
                made = r.get('lines')
            check_stop(rp, job['job_id'])
            if 'marks' in do:
                out.update(run_marks(
                    job, rp, t_all, made))
            check_stop(rp, job['job_id'])
            if 'lipsounds' in do:
                out.update(run_lipsounds(
                    job, rp, t_all, made))
            check_stop(rp, job['job_id'])
            if 'translate' in do:
                out.update(run_translate(
                    job, rp, t_all, made))
            check_stop(rp, job['job_id'])
            if 'voices' in do:
                out.update(run_voices(
                    job, rp, t_all, out.get('translation'),
                    out.get('lines')))
            check_stop(rp, job['job_id'])
            out['action'] = act
            out['total_s'] = round(
                time.time() - t_all)
        elif act == 'stop':
            # Stop was pressed before the job was picked up
            out = {'status': 'stopped',
                   'job_id': job['job_id'],
                   'why': 'Stopped: stopped from the page'}
        else:
            out = {'status': 'error',
                   'job_id': job['job_id'],
                   'why': 'unknown action: '
                   + str(act)}
    except Exception as e:
        print(traceback.format_exc()[-1500:])
        out = {'status': 'error',
               'job_id': job['job_id'],
               'why': (type(e).__name__ + ': '
                       + str(e))[:400]}
    write_json(rp, out)
    return out

def listen():
    print(VERSION, '| listening in temp/ (stops',
          'after the job, or after', IDLE_MIN,
          'minutes without a job). Press Fully',
          'automatic in the page now.')
    try:
        api_key()
        print('Gemini key read')
    except Exception as e:
        print('Gemini key NOT read yet:', type(e).__name__)
    t0 = time.time()
    last = t0
    active = t0
    done = 0
    STATE['state'] = 'listening'
    try:
        while time.time() - t0 < MAX_MIN * 60 \
                and not STOP['now']:
            for jf in sorted(
                    glob.glob(P + '*_job.json')):
                job = read_json(jf)
                rp = jf.replace('_job.json',
                                '_result.json')
                res = read_json(rp)
                if not job or not res:
                    continue
                if res.get('job_id') != \
                        job.get('job_id'):
                    continue
                st = res.get('status')
                if st == 'waiting' or (
                        st == 'working'
                        and res.get('run') != RUN_ID):
                    print('job', job['job_id'],
                          'found:',
                          os.path.basename(jf),
                          '| action:',
                          job.get('action'))
                    out = handle(job, rp)
                    STATE['state'] = 'listening'
                    STATE['step'] = ''
                    print('finished:',
                          out.get('status'),
                          '| total',
                          out.get('total_s'), 's')
                    print(json.dumps(out)[:900])
                    done += 1
                    active = time.time()
                    if STOP_AFTER_JOB:
                        STOP['now'] = True
            if time.time() - active > IDLE_MIN * 60:
                print('no job for', IDLE_MIN,
                      'minutes: stopping to save',
                      'Colab time.')
                break
            if time.time() - last > 300:
                last = time.time()
                print('still listening,',
                      round((time.time() - t0) / 60),
                      'min, jobs handled:', done)
            time.sleep(POLL)
    finally:
        STATE['state'] = 'stopped'
        STOP['now'] = True
        for bf in glob.glob(P + '*_beat.json'):
            try:
                write_json(bf, {
                    'n': int(time.time()),
                    't': time.time(),
                    'state': 'stopped', 'step': '',
                    'version': VERSION})
            except Exception:
                pass
    print('stopped. Run the launcher cell again to listen.')
    print('END OF BLOCK ' + VERSION)
    if UNASSIGN:
        print('Releasing the Colab machine now, so',
              'nothing keeps running or costing.')
        time.sleep(3)
        try:
            from google.colab import runtime
            runtime.unassign()
        except Exception as e:
            print('could not release the machine:',
                  e, '| use Runtime > Disconnect and',
                  'delete runtime')

listen()
