import json, pickle, base64, numpy as np
from collections import Counter
from lenia import *
from reef import crop_body

V = pickle.load(open('verify.pkl', 'rb')); pop = pickle.load(open('illum.pkl', 'rb'))['pop']
old = {d['id']: d for d in json.load(open('data.json'))}
RS = json.load(open('strict_panel.json'))             # strict robustness, by key
EL = pickle.load(open('elites_named.pkl', 'rb'))      # list of dicts with key,name,kind,note,g,A,fit,...
DIV = pickle.load(open('div_named.pkl', 'rb'))
CH = ['red', 'green', 'blue']
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def kern(p):
    return [dict(k=k, src=int(SRC[k]), dst=int(DST[k]), mu=float(p['mu'][0, k]), sigma=float(p['sigma'][0, k]),
                 h=float(p['h'][0, k]), r=float(p['r'][0, k]), b=[float(x) for x in p['b'][0, k]])
            for k in range(K) if p['h'][0, k] > 0]


def entry(key, ident, name, kind, note, origin, g, A, robust=None):
    """A: float [C,N,N] state the page starts from"""
    p = decode(g[None]); A = np.clip(A, 0, 1).astype(np.float32)
    body = crop_body(A)
    return dict(key=key, id=ident, name=name, kind=kind, note=note, origin=origin, R=float(p['R'][0]), kernels=kern(p),
                state=b64((A * 255).astype(np.uint8).transpose(1, 2, 0)), body=b64((body * 255).astype(np.uint8).transpose(1, 2, 0)),
                m=int(body.shape[-1]), robust=robust)


ZOO = [(19, 'Ring glider', 'Glider', 'A single ring with a dense leading edge that travels in a straight line at about one cell per time unit. It kept one body and a steady mass through 4,000 test steps. It sits on the edge of healing: a disc of radius 5 cut through it grows back, radius 8 kills it, and radius 6 heals or kills depending on the moment in its cycle you cut. Try the wound test at different sizes. It cannot meet its own kind: two Ring gliders within about 32 cells of each other merge and flood the world (see Experiments).'),
       (134, 'Rosette drifter', 'Glider', 'A small pulsing rosette that drifts at about a third of the Ring glider\'s pace. It is fragile: a copy shifted by a few cells flooded the world in one control run, because tiny rounding differences tip it into runaway growth.'),
       (165, 'Mortal glider', 'Glider', 'Moves at about 0.8 cells per time unit and now and then sheds a fragment that fades. In testing it was still travelling at step 2,000 and gone by step 3,000.'),
       (208, 'Trefoil', 'Sessile', 'A three-lobed knot that stays where it is and barely changes. Its mass stayed between 398 and 420 for 4,000 test steps, and it shares a world peacefully with the blue glider at every coupling tested.'),
       (168, 'Slow dividers', 'Divider', 'Four round cells that split occasionally. A test run counted ten cells after 2,000 steps, and the total mass levelled off near double the starting value by step 3,000.'),
       (294, 'Cell culture', 'Divider', 'Cells that divide steadily and space themselves out. Eight became about fifty in 2,000 test steps, and by step 3,000 the lattice had filled the world.'),
       (41, 'Rosette pack', 'Pack', 'A loose group of small rosettes that wander, clump and separate. The group was still going after 4,000 test steps with its mass rising and falling rather than settling.'),
       (2, 'Bead worm', 'Shape-shifter', 'Beaded bodies that fuse into a worm and pinch apart again. Fragile: the same body placed a few cells away died in a control run.'),
       (151, 'Ladder worm', 'Colony', 'A rung-patterned strip that lengthens from both ends. It tripled its mass in 2,000 test steps and then levelled off.'),
       (6, 'Spotted colony', 'Colony', 'A crescent that closes into a disc and grows outward with a spotted interior and a dotted rim. Still growing at step 4,000 in testing.'),
       (330, 'Ringed egg', 'Colony', 'Concentric shells that grow slowly, bulge into a rounded triangle, then lose their symmetry. Its mass tripled between steps 2,000 and 3,000.'),
       (5, 'Brain coral', 'Colony', 'A folded labyrinth of stripes that expands for about 1,000 steps. Its fate is sensitive: one test run kept growing past step 2,000, another collapsed to a small remnant.'),
       (326, 'Wavefronts', 'Wave', 'Two-tone arcs that sweep outward, wrap around the world and tangle when they meet. They had filled most of the world by step 2,000 in testing.'),
       (286, 'Whirl swarm', 'Swarm', 'Small whirling cells that multiply fast and jostle. Mass quadrupled in the first 1,000 test steps and the crowd keeps churning after the world is full.')]
LATE = {19, 134, 165, 208, 15, 41, 248, 2}

species = {}
for i, name, kind, note in ZOO:
    A = V['final'][V['ids'].index(i)] if i in LATE else pop[i]['A'].astype(np.float32) / 255
    gen = pop[i].get('gen', 0)
    species[str(i)] = entry(str(i), i, name, kind, note, 'random sample' if gen == 0 else f'search generation {gen}', pop[i]['g'], A, RS.get(str(i)))
# hidden species used in experiments
species['191'] = entry('191', 191, 'Small ring', 'Sessile', 'A small slow ring used as a target in collision tests.', 'round-one search',
                       pop[191]['g'], V['final'][V['ids'].index(191)], RS.get('191'))
for e in EL:
    note = e['note'].replace('despite a perfect score', 'despite a perfect round-2 score').split(' Robustness ')[0].split(' Stays put.')[0].split(' Moves at')[0]
    species[e['key']] = entry(e['key'], e['key'], e['name'], e['kind'], note, 'robustness search', e['g'], e['A'].astype(np.float32) / 255, RS.get(e['key']))
for e in DIV:
    species[e['key']] = entry(e['key'], e['key'], e['name'], e['kind'], e['note'], 'population search', e['g'], e['A'].astype(np.float32) / 255, RS.get(e['key']))


# ---------- round 3 additions ----------
from reef import crop_body as _cb
RC = {r['i']: r for r in pickle.load(open('ridgecheck.pkl', 'rb'))}
REL = [('R189', 189, 'R-fast', 'Fast relative', 'A Ring glider relative from the ridge walk that moves about twice as fast as its parent and heals wounds its parent cannot.'),
       ('R353', 353, 'R-comet', 'Comet relative', 'The fastest verified relative, at about 2.5 cells per time unit, trailing streaks like a comet tail. The fast relatives all move this way, and over 4,000 steps none of the verified ones settled between 1.3 and 2.0.'),
       ('R63', 63, 'R-small-slow', 'Slow relative', 'One of the slowest relatives, at about a third of the Ring glider\'s speed, with a smaller body.'),
       ('R204', 204, 'R-small', 'Small relative', 'A compact relative with one of the smallest bodies on the ridge.')]
for key, i, pk, name, note in REL:
    r = RC[i]
    species[key] = entry(key, key, name, 'Glider', note + f" Measured speed {r['speed']:.2f} cells per time unit over 4,000 steps.", 'ridge walk', r['g'], r['A'], RS.get(pk))
SE = pickle.load(open('strict_elites.pkl', 'rb'))['arch']
for k, key, name, kind, note in (((2, 0), 'S20', 'Rose glider', 'Glider', 'A pink ring glider, slower than the Ring glider but far tougher: it formed from all three starts, healed all three wounds and passed the shifted copy.'),
                                 ((2, 2), 'S22', 'Cyan flotilla', 'School', 'Eight small cyan cells that glide together in loose formation.'),
                                 ((1, 1), 'S11', 'Cyan pair', 'Drifter', 'Two small cells that drift together.'),
                                 ((3, 2), 'S32', 'Swift flotilla', 'School', 'A faster school of about six cells.')):
    e = SE[k]; rob = dict(fit=e['fit'], formed=e['formed'], healed=e['healed'], shift=e['shift'])
    species[key] = entry(key, key, name, kind, note + f" Speed about {e['speed']:.2f} cells per time unit.", 'strict robustness search', e['g'], e['A'].astype(np.float32) / 255, rob)
RP = pickle.load(open('repcheck.pkl', 'rb'))
for r, key, name, note in zip(RP, ('C294', 'C129', 'C169', 'CEV'),
                              ('Cell culture, from one cell', 'Mitotic cells', 'Patient copier', 'Rapid copier'),
                              ('The Cell culture rule started from one isolated cell. On a 256 × 256 world it made 185 separate look-alike cells by step 6,000.',
                               'One cell divides into a disc-shaped colony of near-identical cells. On a 256 × 256 world: 209 cells by step 6,000, still growing at the rim.',
                               'A slower copier: 90 cells by step 6,000 on a 256 × 256 world.',
                               'Evolved from Slow dividers. The fastest copier: 2 → 16 → 45 → 106 bodies in 1,250 steps on a 256 × 256 world, which it fills with about 245 cells, then holds. Here it fills the smaller world in a few hundred steps.')):
    species[key] = entry(key, key, name, 'Self-replicator', note, 'replicator search', r['g'], r['body'], None)
# predator-prey species (hidden: used by experiments)
from pp import setup as _setup
PPX = []
for tag, f, preyname, predname in (('P1', 'pp_v1.pkl', 'Slow dividers', 'Blue glider'), ('P2', 'pp.pkl', 'Roaming school', 'Mortal glider (mutant)')):
    b = pickle.load(open(f, 'rb'))['P'][0]
    A = _setup(b['prey_g'], b['prey_A'], b['pred_g'], b['pred_body'])
    species[tag + 'prey'] = entry(tag + 'prey', tag + 'prey', preyname, 'Prey', '', 'predator-prey search', b['prey_g'], b['prey_A'], None)
    species[tag + 'pred'] = entry(tag + 'pred', tag + 'pred', predname, 'Predator', '', 'predator-prey search', b['pred_g'], A[1], None)
    PPX.append((tag, b))
# reef species exactly as tested (hidden)
FS = pickle.load(open('friend_species.pkl', 'rb')); FMAP = {}
for k, v in FS.items():
    key = 'F' + k; FMAP[k] = key
    from reef import place as _pl
    species[key] = entry(key, key, v['name'], 'Reef species', '', 'reef screen', v['g'], _pl(N, [(v['body'], 64, 64, 0)]), None)

groups = [dict(title='Original zoo', note='The 14 finds from the first search. Pills show the strict robustness score: formed and held steady from three random starts to step 3,000, healed a standard wound, and behaved the same when moved (hover a pill for details).', keys=[str(z[0]) for z in ZOO]),
          dict(title='Self-replicators', note='Each starts as a single cell. Watch it copy itself into a colony of look-alikes.', keys=['CEV', 'C129', 'C169', 'C294']),
          dict(title="Ring glider's relatives", note='Found by walking along the ridge of rules that still glide. See the Neighbourhood tab for the whole ridge.', keys=['R189', 'R353', 'R63', 'R204']),
          dict(title='Strict search finds', note='New creatures from MAP-Elites with the strict robustness score.', keys=['S20', 'S22', 'S11', 'S32']),
          dict(title='Robust archive (round 2)', note='Best creature per behaviour niche from the first robustness search, now shown with the strict score.', keys=[e['key'] for e in EL]),
          dict(title='Stable populations', note='Several separate cells that hold their number without dying out or filling the world. Both score 100% on the strict test.', keys=[e['key'] for e in DIV])]

# ---------- experiments ----------
NAMES = {k: v['name'] for k, v in species.items()}
COL_TEXT = json.load(open('collide_text.json'))
exps = []
for r in pickle.load(open('collide.pkl', 'rb')):
    items = [dict(key=str(i), rot=int(rot), y=float(y), x=float(x)) for i, rot, (y, x) in r['sp']]
    exps.append(dict(name=r['name'], group='Collision', lam=r['lam'], items=items, result=COL_TEXT[r['name']],
                     tag='1 species' if r['same'] else f"λ {r['lam']}"))
R = pickle.load(open('reefexp.pkl', 'rb'))
solo = {k: v for k, v, _ in R['solos']}
pct = lambda x: f'{x * 100:.0f}%' if x < 10 else f'{x:.0f}×'
for r in R['res']:
    a, b = NAMES[r['a']], NAMES[r['b']]; ra, rb = r['ratio']
    lead = {'coexist': 'Both live.', 'growth': 'Both live, but one grows past 3× its start.', 'takeover': 'Runaway growth floods the world.',
            'A wins': f'{b} is lost.', 'B wins': f'{a} is lost.', 'both die': 'Both die.'}[r['cls']]
    txt = f"{lead} After 3,000 steps {a} is at {pct(ra)} of its starting mass and {b} at {pct(rb)}."
    note = [n for n, k in ((a, r['a']), (b, r['b'])) if abs(solo[k] - 1) > 0.3]
    if note: txt += f" Alone, {note[0]} reaches {pct(solo[[k for k in (r['a'], r['b']) if NAMES[k] == note[0]][0]])} by itself."
    items = [dict(key=k, rot=rot, y=y, x=x) for k, rot, y, x in r['items']]
    exps.append(dict(name=f'{a} + {b}', pair=f'{a} + {b}', group='Reef', lam=r['lam'], cls=r['cls'], items=items, result=txt))

POSI = [(40, 40), (88, 88), (40, 88), (88, 40)]
for r in pickle.load(open('groups.pkl', 'rb')) + pickle.load(open('groups2.pkl', 'rb')):
    nm = ' + '.join(FS[k]['name'] for k in r['keys'])
    if r['ok']: txt = f"All {len(r['keys'])} species persist for 4,000 steps, at " + ', '.join(f"{x * 100:.0f}%" for x in r['ratio']) + ' of their starting mass.'
    else: txt = f"Runaway growth: the world is {r['cover'] * 100:.0f}% covered by step 4,000." + (' Each pair of these species coexists on its own.' if r['keys'] == ['208', 'A21', 'R-fast'] else '')
    items = [dict(key=FMAP[k], rot=0, y=POSI[i][0], x=POSI[i][1]) for i, k in enumerate(r['keys'])]
    exps.append(dict(name=nm, group='Multi-species reef', lam=r['lam'], items=items, result=txt, tag=('holds' if r['ok'] else 'floods') + f" · λ {r['lam']}"))
PPT = {'P1': ('Parasite coat', 'Within 300 steps the Blue glider\'s matter forms a ring around every Slow dividers cell. The coated colony then sets off runaway growth around step 1,700 and fills the world, which neither species does alone. The prey senses at 0.5, the predator at 1.0.'),
       'P2': ('Engulfer', 'A mutant Mortal glider closes around one cell of the Roaming school and drifts with it inside for about 3,000 steps. Around step 3,200 the pair sets off runaway growth; alone, neither does. The prey senses at 0.25, the predator at 0.5.')}
for tag, b in PPX:
    T = __import__('scipy.ndimage', fromlist=['x']).uniform_filter(b['prey_A'].sum(0), 24, mode='wrap')
    y, x = np.unravel_index(np.argmin(T), T.shape)
    exps.append(dict(name=PPT[tag][0], group='Predator and prey', lam=[b['lp'], b['lq']], result=PPT[tag][1], tag='2 species',
                     items=[dict(key=tag + 'prey', full=True, rot=0, y=0, x=0), dict(key=tag + 'pred', full=True, rot=0, y=0, x=0)]))

# ---------- neighbourhood ----------
S = pickle.load(open('sweep19.pkl', 'rb'))
res = {r['v']: r for r in S['res']}
P0 = S['P0']; rows = []
for k in S['active']:
    for name, sym in (('mu', 'μ'), ('sigma', 'σ'), ('r', 'r')):
        ms = S['MULT']; rr = [res[(name, k, m)] for m in ms]
        full = {'mu': 'growth centre μ', 'sigma': 'growth width σ', 'r': 'reach r'}[name]
        rows.append(dict(label=f'k{k} {sym}', title=f'Kernel {k} ({CH[SRC[k]]}→{CH[DST[k]]}) {full}', name=name, k=k,
                         cls=[x['cls'] for x in rr], speed=[x['speed'] for x in rr]))
rows.append(dict(label='R', title='World radius R (all kernels)', name='R', k=-1, cls=[res[('R', -1, m)]['cls'] for m in S['MULT']], speed=[res[('R', -1, m)]['speed'] for m in S['MULT']]))
for k in S['active']:
    rr = [res[('h', k, m)] for m in S['HMULT']]
    rows.append(dict(label=f'k{k} h', title=f'Kernel {k} ({CH[SRC[k]]}→{CH[DST[k]]}) strength h', name='h', k=k, cls=[x['cls'] for x in rr], speed=[x['speed'] for x in rr]))
cnt = Counter(r['cls'] for r in S['res'] if r['v'][0] != 'base'); tot = sum(cnt.values())
base = res[('base', -1, 1.0)]
sweep = dict(key='19', mults=S['MULT'], hmults=S['HMULT'], rows=rows, baseSpeed=base['speed'],
             intro=f"Each square is one copy of the adult Ring glider with a single rule parameter changed, run for 1,000 steps. Of {tot} variants, {cnt['glides']} still glide ({cnt['glides'] * 100 // tot}%). Click a square to watch that variant.",
             outro=open('sweep_outro.txt').read().strip())

RD = pickle.load(open('ridge.pkl', 'rb')); RCL = pickle.load(open('ridgecheck.pkl', 'rb'))
okset = {r['i'] for r in RCL if r['ok']}
pts = [[round(n['speed'], 3), round(n['area'] * 1000, 2), int(i in okset)] for i, n in enumerate(RD['nodes'][1:])]
Vr = V['res'][V['ids'].index(19)]
ridge = dict(pts=pts, origin=[1.0, round(Vr['area'] * 1000, 2)],
             zoo=[dict(key=k, speed=RC[i]['speed'], size=RC[i]['area'] * 1000) for k, i, *_ in REL],
             intro=f"Each dot is a relative of the Ring glider accepted by the ridge walk: {len(pts)} of {RD['tried']} mutants still glided after 1,000 steps from the adult body. Green dots also passed 4,000 steps and the shifted-copy control (28 of 41 checked). Click a ringed dot to watch it.",
             outro="Speed in cells per time unit, measured over the last 500 of 1,000 steps (the 4,000-step speeds of zoo relatives differ slightly). Body size is the share of the world above 0.1 density.")
DATA = dict(species=species, groups=groups, experiments=exps, sweep=sweep, ridge=ridge,
            multiIntro='Groups found by the reef-friendliness screen, run for 4,000 steps. A trio that is friendly pair by pair can still flood together.',
            ppIntro='Two pairings from the predator-prey searches. Neither shows sustained population cycles; both show a predator acting on prey cells before things run away.',
            reefIntro=open('reef_intro.txt').read().strip(), findings=open('findings3.html').read() + open('findings.html').read())
html = open('page2.html').read()
eng = open('engine.js').read().split("if (typeof module")[0]
sim = open('sim.js').read().split("if (typeof module")[0]
html = html.replace('/*ENGINE*/', eng).replace('/*SIM*/', sim).replace('const DATA = /*DATA*/;', 'const DATA = ' + json.dumps(DATA, separators=(',', ':')) + ';')
open('index.html', 'w').write(html)
print('bytes', len(html), 'species', len(species), 'experiments', len(exps))
