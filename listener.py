# listener.py (version N3): jobs from the page, heartbeat, prepare.
# Started by the launcher cell in Colab. Same code for every project.
B = globals().get('B', '/content/drive/MyDrive/basque-dubbing/')
VERSION = 'N3 prepare'
POLL = 5
MAX_MIN = globals().get('MAX_MIN', 120)
IDLE_MIN = globals().get('IDLE_MIN', 15)
STOP_AFTER_JOB = globals().get('STOP_AFTER_JOB', True)
UNASSIGN = globals().get('UNASSIGN', True)
import os, sys, json, time, glob, subprocess
import threading, csv, importlib, gc, traceback

P = B + 'projects/'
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

def write_json(path, obj):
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
    with torch.no_grad():
        src = apply_model(
            model, inp, split=True,
            overlap=0.25, shifts=0)[0]
    src = src.numpy() * std + mean
    v = src[model.sources.index('vocals')]
    sf.write(voice, v.T, sr, subtype='PCM_16')
    sf.write(back, (src.sum(axis=0) - v).T, sr,
             subtype='PCM_16')
    del model, src, inp
    gc.collect()

def transcribe_words(voice, wf, lang):
    import librosa
    from faster_whisper import WhisperModel
    a = librosa.load(voice, sr=16000,
                     mono=True)[0]
    wm = WhisperModel('large-v3', device='cpu',
                      compute_type='int8')
    segs, info = wm.transcribe(
        a, language=lang, beam_size=5,
        vad_filter=True, word_timestamps=True)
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

def run_prepare(job, rp):
    t_all = time.time()
    proj = job['project']
    vn = (job.get('video') or {}).get('name', '')
    vp = B + 'clips/' + vn
    if not os.path.exists(vp):
        raise RuntimeError(
            'video not found in clips/: ' + vn)
    lang = job.get('language')
    A = B + 'audio/' + proj + '/'
    os.makedirs(A, exist_ok=True)
    os.makedirs(B + 'scripts', exist_ok=True)
    orig = A + 'original.wav'
    voice = A + 'voice.wav'
    back = A + 'background.wav'
    wf = B + 'scripts/' + proj + '_words.csv'
    secs, skipped = {}, []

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
        'total_s': round(time.time() - t_all),
        'first_words': ' '.join(first),
        'files': ['audio/' + proj + '/original.wav',
                  'audio/' + proj + '/voice.wav',
                  'audio/' + proj + '/background.wav',
                  'scripts/' + proj + '_words.csv']}

def handle(job, rp):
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
        elif act == 'prepare':
            out = run_prepare(job, rp)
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
    print(VERSION, '| listening in projects/ (stops',
          'after the job, or after', IDLE_MIN,
          'minutes without a job). Press Fully',
          'automatic in the page now.')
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
    print('END OF BLOCK N3')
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
