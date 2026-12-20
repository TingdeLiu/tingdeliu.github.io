(function () {
  'use strict';
  // Pixel runner on /relax/: jump ground hazards, duck mid drones, fast-fall slam,
  // stomp drones to bounce-chain, build combo multipliers, and survive Reviewer 2 raids.
  var stage = document.querySelector('[data-relax-stage]');
  if (!stage) return;
  var canvas = stage.querySelector('[data-relax-canvas]');
  var message = stage.querySelector('[data-relax-message]');
  var scoreEl = document.querySelector('[data-relax-score]');
  var bestEl = document.querySelector('[data-relax-best]');
  var levelEl = document.querySelector('[data-relax-level]');
  var shieldBtn = document.querySelector('[data-relax-shield]');
  var shieldBar = document.querySelector('[data-relax-shield-bar]');
  var modeBtn = document.querySelector('[data-relax-mode]');
  var muteBtn = document.querySelector('[data-relax-mute]');
  var comboEl = document.querySelector('[data-relax-combo]');
  var skinBtn = stage.querySelector('[data-relax-skin]');
  var skinIcon = skinBtn.querySelector('canvas');
  var chargesEl = document.querySelector('[data-relax-charges]');
  var perkEl = document.querySelector('[data-relax-perk]');
  var touchDuckBtn = document.querySelector('[data-relax-touch-duck]');
  var touchJumpBtn = document.querySelector('[data-relax-touch-jump]');
  var ctx = canvas.getContext('2d');

  var H = 120;                // logical height in game pixels
  var GROUND = 104;
  var DINO_X = 24;
  var GRAVITY = 1350;
  var HOLD_GRAVITY = 720;     // lighter gravity while jump is held and rising
  var JUMP_SPEED = 310;
  var CUT_SPEED = 135;        // releasing early gives a crisp short hop
  var FAST_FALL_SPEED = 420;  // pressing Down in mid-air slams down fast
  var STOMP_BOUNCE = 265;     // upward bounce when stomping a drone
  var STOMP_HOLD_BOUNCE = 305;
  var BUFFER_MS = 125;        // jump buffer right before landing
  var SHIELD_SECONDS = 3.0;
  var MAX_CHARGES = 3;
  var SHIELD_METER_MAX = 12;
  var SMASH_BONUS = 15;
  var STOMP_BONUS = 25;
  var STAR_BONUS = 5;
  var CLOSE_BONUS = 12;
  var DUCK_BONUS = 10;
  var R2_DODGE_BONUS = 40;
  var R2_STOMP_BONUS = 80;
  var R2_ACCEPT_BONUS = 120;
  var COMBO_DURATION = 3.6;
  var CAPY_MULTIPLIER = 1.5;
  var HARD_MULTIPLIER = 1.5;
  var HEART_GRACE = 1.1;
  var BEST_KEY = 'relax-runner-best';
  var BEST_HARD_KEY = 'relax-runner-best-hard';
  var SKIN_KEY = 'relax-runner-skin';
  var MODE_KEY = 'relax-runner-hard';
  var MUTE_KEY = 'relax-runner-muted';
  var ROLL_MS = 700;
  var SLEEP_MS = 30000;

  var TEXT = {
    zh: {
      start: '按空格或点击开始 · ↓ 可下蹲/速降，踩无人机可弹跳',
      night: '这么晚还在读论文？来一局硬核热身 · 按空格开始',
      paused: '已暂停 · 按空格或点击继续',
      oops: '撞到啦 · ',
      again: '按空格或点击再来一次',
      revise: '按空格或点击再改一版',
      best: function (n) { return '新纪录 ' + n + '！'; },
      majorRevision: 'Reviewer 2 要求大修 · ',
      r2Incoming: 'Reviewer 2 降临！躲过弹幕后踩头反杀',
      rebuttal: 'Rebuttal 成功 +',
      accepted: 'Accepted! +',
      heart: '爱心护罩挡下了一击',
      shieldReady: '护盾充能完成！按 X 开启',
      repeat: '（又是它）',
      bang: '！',
      faster: '速度飙升！',
      modeNormal: '标准',
      modeHard: '硬核',
      modeSwitchedHard: '已切换硬核模式：起步更快、得分 ×1.5',
      modeSwitchedNormal: '已切换标准模式',
      sfxOn: '音 开',
      sfxOff: '静音',
      summary: function (s) {
        var parts = ['最高连击 ×' + s.maxCombo];
        if (s.stomps) parts.push('踩杀 ' + s.stomps);
        if (s.rebuttals) parts.push('Rebuttal ' + s.rebuttals);
        if (s.stars) parts.push('星星 ' + s.stars);
        return parts.join(' · ');
      },
      tips: [
        '',
        '中空无人机可下蹲躲过，也可踩头弹跳',
        '跳蹲连段 & 踩踏链开启！',
        '注意右侧「!」预警：冲刺无人机 & 弹跳球',
        'Reviewer 2 审稿弹幕来袭！',
        '高速节奏区：保持连击！'
      ],
      skins: {
        dino: ['小恐龙', 'N 普通'], tank: ['履带小车', 'N 普通'], hover: ['悬浮蛋仔', 'N 普通'],
        dog: ['机器狗', 'SR 史诗'], robot: ['铁皮机器人', 'SSR 传说'], capy: ['金色卡皮巴拉', 'UR 金色传说']
      }
    },
    en: {
      start: 'Space / tap to run · ↓ to duck/drop · land on drones to stomp',
      night: 'Still reading papers this late? One crisp run, then bed · Press Space',
      paused: 'Paused · Space or tap to resume',
      oops: 'Crashed · ',
      again: 'Space or tap to try again',
      revise: 'Space or tap to revise & resubmit',
      best: function (n) { return 'New best: ' + n + '! '; },
      majorRevision: 'Reviewer 2 asks for major revisions · ',
      r2Incoming: 'Reviewer 2 raid! Dodge darts, then stomp to rebut',
      rebuttal: 'Rebuttal accepted +',
      accepted: 'Accepted! +',
      heart: 'Heart shield blocked a hit',
      shieldReady: 'Shield charged! Press X to activate',
      repeat: ' (again!)',
      bang: '!',
      faster: 'Speed surge!',
      modeNormal: 'Normal',
      modeHard: 'Hard',
      modeSwitchedHard: 'Hard mode: faster start, denser waves, 1.5x score',
      modeSwitchedNormal: 'Normal mode selected',
      sfxOn: 'SFX ON',
      sfxOff: 'MUTE',
      summary: function (s) {
        var parts = ['Max ×' + s.maxCombo];
        if (s.stomps) parts.push('Stomps ' + s.stomps);
        if (s.rebuttals) parts.push('Rebuttals ' + s.rebuttals);
        if (s.stars) parts.push('Stars ' + s.stars);
        return parts.join(' · ');
      },
      tips: [
        '',
        'Duck under mid drones — or stomp their tops!',
        'Hop-duck combos & stomp chains unlocked',
        'Watch for ! alerts: sniper drones & bouncers',
        'Reviewer 2 boss raids incoming!',
        'High-speed gauntlet: keep the combo alive!'
      ],
      skins: {
        dino: ['Dino', 'N Common'], tank: ['Tread Cart', 'N Common'], hover: ['Hover Egg', 'N Common'],
        dog: ['Robot Dog', 'SR Epic'], robot: ['Tin Robot', 'SSR Legendary'], capy: ['Golden Capybara', 'UR Golden Legend']
      }
    }
  };
  var T = /^en/i.test(document.documentElement.lang) ? TEXT.en : TEXT.zh;

  // --- Character pixel silhouettes (20 x 17 before outline trace) ---
  var BODY = [
    '...........#######..',
    '..........#########.',
    '..........######we#.',
    '..........######ee#.',
    '..........#########.',
    '..........#########.',
    '..........#####.....',
    '.....s.s.s#######...',
    '....############....',
    '..#############b#...',
    '##############bb.##.',
    '...###########bb#...',
    '.....#########b#....',
    '......#########.....'
  ];
  var LEGS = [
    ['......##...##.......', '......#.....#.......', '......##....##......'],
    ['.......##.##........', '.......#...#........', '......##...##.......'],
    ['......##..##........', '......##..##........', '....................']
  ];
  var ROBOT_BODY = [
    '.............a......',
    '.............g......',
    '.........mmmmmmmmm..',
    '.........moommmoom..',
    '.........moommmoom..',
    '.........mmmmmmmmm..',
    '.........mmvgvgvmm..',
    '.........mmmmmmmmm..',
    '............ggg.....',
    '........gmmmmmmmmmg.',
    '........gmmvvvvvmmg.',
    '........gmmvawavmmg.',
    '........g.mmmmmmm.g.',
    '..........mmmmmmm...'
  ];
  var ROBOT_LEGS = [
    ['..........gg..gg....', '.........gg....gg...', '........mmm....mmm..'],
    ['..........g....g....', '..........g....g....', '.........mm....mm...'],
    ['..........gg..gg....', '..........mm..mm....', '....................']
  ];
  var HOVER_BODY = [
    '..........mmmmm.....',
    '........mmmmmmmmm...',
    '.......mmvvvvvvvmm..',
    '.......mvvvvvvvvvm..',
    '.......mvvovvvovvm..',
    '.......mvvovvvovvm..',
    '.......mmvvvvvvvmm..',
    '........mmmmmmmmm...',
    '......g..mmmmmmm..g.',
    '......gg.mmaammm.gg.',
    '.........mmmmmmm....',
    '..........mmmmm.....',
    '...........ggg......',
    '....................'
  ];
  var HOVER_LEGS = [
    ['..........aaaaa.....', '...........aaa......', '....................'],
    ['...........aaa......', '..........aaaaa.....', '...........aaa......'],
    ['..........aaaaa.....', '.........aaaaaaa....', '..........aa.aa.....']
  ];
  var TANK_BODY = [
    '....................',
    '........mmmm.mmmm...',
    '.......mvvvvmvvvvm..',
    '.......mvvwvmvvwvm..',
    '.......mvvvvmvvvvm..',
    '........mmmm.mmmm...',
    '...........gg.......',
    '...........gg.......',
    '......mmmmmmmmmmm...',
    '......mmaammmmmmm.g.',
    '......mmmmmmmmmmmgg.',
    '......mmmmmmmmmmm...',
    '......mmmmmmmmmmm...',
    '....................'
  ];
  var TANK_LEGS = [
    ['.....vvvvvvvvvvvvv..', '....vgvvgvvgvvgvvgv.', '.....vvvvvvvvvvvvv..'],
    ['.....vvvvvvvvvvvvv..', '....vvgvvgvvgvvgvvv.', '.....vvvvvvvvvvvvv..'],
    ['.....vvvvvvvvvvvvv..', '....vgvvgvvgvvgvvgv.', '.....vvvvvvvvvvvvv..']
  ];
  var DOG_BODY = [
    '....................',
    '....................',
    '....................',
    '...............mmm..',
    '..............mmmmmm',
    '..............mvovvm',
    '..............mmmmm.',
    '..a..........mm.....',
    '...g.mmmmmmmmmm.....',
    '....mmmmmmmmmmmm....',
    '....mmaammmmmmmm....',
    '....mmmmmmmmmmmm....',
    '.....gg......gg.....',
    '.....gg......gg.....'
  ];
  var DOG_LEGS = [
    ['.....g........g.....', '....g..........g....', '...mm.........mm....'],
    ['......g......g......', '.......g......g.....', '......mm.....mm.....'],
    ['......g......g......', '.....g........g.....', '....................']
  ];
  var CAPY_BODY = [
    '.............g......',
    '............aaa.....',
    '...........aaaaa....',
    '...........aaaaa....',
    '............aaa.....',
    '...........dyyyyyy..',
    '..........yyyyyyyyy.',
    '..........yyyyyeyyyy',
    '...yyyyyyyyyyyyyyydd',
    '..yhhyyyyyyyyyyyyyy.',
    '.yhyyyyyyyyyyyyyyyy.',
    '.yyyyyyyyyyyyyyyyy..',
    '.dyyyyyyyyyyyyyyyy..',
    '..ddyyyyyyyyyyyyy...'
  ];
  var CAPY_LEGS = [
    ['...yy........yy.....', '...yy........yy.....', '...dd........dd.....'],
    ['....yy......yy......', '....yy......yy......', '....dd......dd......'],
    ['...yy........yy.....', '...dd........dd.....', '....................']
  ];
  var GOLD = { y: '#e0b03c', d: '#9c7419', h: '#fff3c4' };
  var FLAMES = [['.a.', 'awa', 'awa', '.a.'], ['aaa', 'awa', '.w.', '.a.']];
  var FLAME_X = [10, 14];
  var FLAME_CORE = '#ffd08a';

  // Pads a silhouette by 1px and outlines touching empty pixels with ink (k).
  function trace(rows) {
    var grid = [Array(rows[0].length + 3).join('.')].concat(rows.map(function (r) { return '.' + r + '.'; }));
    return grid.map(function (row, y) {
      return row.replace(/\./g, function (ch, x) {
        var near = [grid[y - 1] && grid[y - 1][x], grid[y + 1] && grid[y + 1][x], row[x - 1], row[x + 1]];
        return near.some(function (n) { return n && n !== '.'; }) ? 'k' : '.';
      });
    });
  }

  function build(body, legs) { return legs.map(function (l) { return trace(body.concat(l)); }); }
  function swap(rows, from, to) { return rows.map(function (r) { return r.replace(from, to); }); }

  // Creates two compact 10-row crouching run frames for any skin while preserving eyes & key features.
  function buildCrouch(body, legs, picks) {
    return [0, 1].map(function (idx) {
      var full = body.concat(legs[idx]);
      var compact = picks.map(function (rowIdx, i) {
        var r = full[rowIdx];
        // Slight forward lean on upper rows so crouching looks fast and dynamic.
        if (i < 4) r = r.slice(1) + '.';
        return r;
      });
      return trace(compact);
    });
  }

  var FRAMES = build(BODY, LEGS);
  var DEAD = FRAMES[0].slice();
  DEAD[3] = DEAD[3].slice(0, 17) + 'e#' + DEAD[3].slice(19);
  DEAD[4] = DEAD[4].slice(0, 17) + '#e' + DEAD[4].slice(19);
  var SLEEP = FRAMES[0].slice();
  SLEEP[3] = SLEEP[3].slice(0, 17) + '##' + SLEEP[3].slice(19);
  var DINO_W = FRAMES[0][0].length;
  var DINO_H = FRAMES[0].length;

  var ROBOT_FRAMES = build(ROBOT_BODY, ROBOT_LEGS);
  var ROBOT_SLEEP = ROBOT_FRAMES[0].slice();
  ROBOT_SLEEP[4] = ROBOT_SLEEP[4].replace(/o/g, 'm');
  ROBOT_SLEEP[5] = ROBOT_SLEEP[5].replace(/o/g, 'v');

  var HOVER = build(HOVER_BODY, HOVER_LEGS);
  var TANK = build(TANK_BODY, TANK_LEGS);
  var DOG = build(DOG_BODY, DOG_LEGS);
  var CAPY = build(CAPY_BODY, CAPY_LEGS);

  var SKINS = {
    dino: {
      weight: 27, frames: FRAMES, dead: DEAD, sleep: SLEEP,
      crouch: buildCrouch(BODY, LEGS, [1, 2, 3, 4, 7, 9, 10, 12, 14, 16]),
      hit: [5, 3, 2]
    },
    tank: {
      weight: 27, frames: TANK, dead: swap(TANK[0], /[wa]/g, 'g'), sleep: swap(TANK[0], /w/g, 'v'),
      crouch: buildCrouch(TANK_BODY, TANK_LEGS, [1, 2, 3, 4, 8, 9, 10, 14, 15, 16]),
      hit: [5, 2, 2]
    },
    hover: {
      weight: 27, frames: HOVER, dead: swap(HOVER[0], /[oa]/g, 'g'), sleep: swap(HOVER[0], /o/g, 'v'),
      crouch: buildCrouch(HOVER_BODY, HOVER_LEGS, [1, 2, 4, 5, 6, 8, 9, 10, 14, 15]),
      hit: [8, 3, 1]
    },
    dog: {
      weight: 14, frames: DOG, dead: swap(DOG[0], /[oa]/g, 'g'), sleep: swap(DOG[0], /o/g, 'm'),
      crouch: buildCrouch(DOG_BODY, DOG_LEGS, [3, 4, 5, 6, 8, 9, 10, 11, 14, 16]),
      hit: [5, 1, 3]
    },
    robot: {
      weight: 4, frames: ROBOT_FRAMES, dead: swap(ROBOT_FRAMES[0], /[oa]/g, 'g'), sleep: ROBOT_SLEEP,
      crouch: buildCrouch(ROBOT_BODY, ROBOT_LEGS, [0, 2, 3, 4, 6, 9, 10, 11, 14, 16]),
      hit: [9, 3, 3]
    },
    capy: {
      weight: 1, frames: CAPY, dead: swap(CAPY[0], /e/g, 'd'), sleep: swap(CAPY[0], /e/g, 'd'),
      crouch: buildCrouch(CAPY_BODY, CAPY_LEGS, [1, 2, 5, 6, 7, 8, 9, 11, 14, 16]),
      hit: [3, 1, 4]
    }
  };
  var CROUCH_H = SKINS.dino.crouch[0].length; // 11px tall

  var NIGHT = { paper: '#161a26', panel: '#252a3a', ink: '#e9e6da', muted: '#8d91a3', rule: '#2d3245', accent: '#e39572', selection: '#6e4a3c' };

  var SHIELD_SPRITE = trace([
    '#######',
    '#ww####',
    '#w#####',
    '#######',
    '.#####.',
    '..###..',
    '...#...'
  ]);
  var STAR_SPRITE = [
    '..a..',
    '.awa.',
    'awwaa',
    '.awa.',
    '..a..'
  ];
  var STAR_SPRITE_ALT = [
    '..w..',
    '.a#a.',
    'w###w',
    '.a#a.',
    '..w..'
  ];

  // Crisp 3x5 pixel font for floating canvas popups and boss glyphs.
  var FONT = {
    '0': ['###', '#.#', '#.#', '#.#', '###'],
    '1': ['.#.', '##.', '.#.', '.#.', '###'],
    '2': ['###', '..#', '###', '#..', '###'],
    '3': ['###', '..#', '###', '..#', '###'],
    '4': ['#.#', '#.#', '###', '..#', '..#'],
    '5': ['###', '#..', '###', '..#', '###'],
    '6': ['###', '#..', '###', '#.#', '###'],
    '7': ['###', '..#', '..#', '.#.', '.#.'],
    '8': ['###', '#.#', '###', '#.#', '###'],
    '9': ['###', '#.#', '###', '..#', '###'],
    '+': ['...', '.#.', '###', '.#.', '...'],
    '!': ['.#.', '.#.', '.#.', '...', '.#.'],
    'A': ['.#.', '#.#', '###', '#.#', '#.#'],
    'B': ['##.', '#.#', '##.', '#.#', '##.'],
    'C': ['###', '#..', '#..', '#..', '###'],
    'D': ['##.', '#.#', '#.#', '#.#', '##.'],
    'E': ['###', '#..', '##.', '#..', '###'],
    'F': ['###', '#..', '##.', '#..', '#..'],
    'G': ['###', '#..', '#.#', '#.#', '###'],
    'H': ['#.#', '#.#', '###', '#.#', '#.#'],
    'I': ['###', '.#.', '.#.', '.#.', '###'],
    'K': ['#.#', '#.#', '##.', '#.#', '#.#'],
    'L': ['#..', '#..', '#..', '#..', '###'],
    'M': ['#.#', '###', '###', '#.#', '#.#'],
    'N': ['###', '#.#', '#.#', '#.#', '#.#'],
    'O': ['###', '#.#', '#.#', '#.#', '###'],
    'P': ['###', '#.#', '###', '#..', '#..'],
    'R': ['##.', '#.#', '##.', '#.#', '#.#'],
    'S': ['###', '#..', '###', '..#', '###'],
    'T': ['###', '.#.', '.#.', '.#.', '.#.'],
    'U': ['#.#', '#.#', '#.#', '#.#', '###'],
    'V': ['#.#', '#.#', '#.#', '#.#', '.#.'],
    'X': ['#.#', '#.#', '.#.', '#.#', '#.#']
  };

  // --- Retro Web Audio synthesizer (zero external assets) ---
  var audioCtx = null;
  var muted = false;
  try { muted = localStorage.getItem(MUTE_KEY) === '1'; } catch (e) { muted = false; }

  function ensureAudio() {
    if (muted) return null;
    if (!audioCtx) {
      var AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      try { audioCtx = new AC(); } catch (e) { return null; }
    }
    if (audioCtx.state === 'suspended') {
      try { audioCtx.resume(); } catch (e) { /* ignore */ }
    }
    return audioCtx;
  }

  function tone(f1, f2, dur, type, vol, delay) {
    var ac = ensureAudio();
    if (!ac) return;
    var t = ac.currentTime + (delay || 0);
    var osc = ac.createOscillator();
    var gain = ac.createGain();
    osc.type = type || 'square';
    osc.frequency.setValueAtTime(f1, t);
    if (f2 && f2 !== f1) osc.frequency.exponentialRampToValueAtTime(Math.max(20, f2), t + dur);
    gain.gain.setValueAtTime(vol || 0.06, t);
    gain.gain.exponentialRampToValueAtTime(0.0008, t + dur);
    osc.connect(gain);
    gain.connect(ac.destination);
    osc.start(t);
    osc.stop(t + dur + 0.01);
  }

  function noiseBurst(dur, vol, delay) {
    var ac = ensureAudio();
    if (!ac) return;
    var t = ac.currentTime + (delay || 0);
    var len = Math.max(1, Math.floor(ac.sampleRate * dur));
    var buf = ac.createBuffer(1, len, ac.sampleRate);
    var data = buf.getChannelData(0);
    for (var i = 0; i < len; i++) data[i] = (Math.random() * 2 - 1) * (1 - i / len);
    var src = ac.createBufferSource();
    src.buffer = buf;
    var gain = ac.createGain();
    gain.gain.setValueAtTime(vol || 0.07, t);
    gain.gain.exponentialRampToValueAtTime(0.001, t + dur);
    src.connect(gain);
    gain.connect(ac.destination);
    src.start(t);
  }

  var sfx = {
    jump: function () { tone(250, 520, 0.08, 'square', 0.045); },
    duck: function () { tone(200, 120, 0.045, 'triangle', 0.045); },
    slam: function () { tone(360, 95, 0.08, 'sawtooth', 0.05); },
    land: function () { noiseBurst(0.04, 0.045); },
    star: function (c) {
      var base = 520 + Math.min(c, 5) * 65;
      tone(base, base * 1.35, 0.065, 'triangle', 0.055);
    },
    close: function (c) {
      var base = 760 + Math.min(c, 5) * 70;
      tone(base, base * 1.25, 0.055, 'sine', 0.05);
    },
    stomp: function (chain) {
      var base = 240 + Math.min(chain, 6) * 75;
      noiseBurst(0.05, 0.06);
      tone(base, base * 2.1, 0.11, 'square', 0.055);
    },
    smash: function () {
      noiseBurst(0.07, 0.07);
      tone(190, 90, 0.08, 'sawtooth', 0.05);
    },
    shieldGet: function () {
      tone(523, 523, 0.06, 'triangle', 0.055, 0);
      tone(659, 659, 0.06, 'triangle', 0.055, 0.05);
      tone(784, 784, 0.07, 'triangle', 0.055, 0.1);
      tone(1046, 1046, 0.11, 'triangle', 0.06, 0.15);
    },
    shieldOn: function () { tone(240, 880, 0.16, 'triangle', 0.065); },
    warn: function () {
      tone(740, 740, 0.045, 'square', 0.04, 0);
      tone(920, 920, 0.05, 'square', 0.04, 0.075);
    },
    level: function () {
      tone(523, 523, 0.06, 'square', 0.045, 0);
      tone(659, 659, 0.06, 'square', 0.045, 0.065);
      tone(784, 987, 0.12, 'square', 0.05, 0.13);
    },
    r2In: function () {
      tone(587, 587, 0.07, 'sawtooth', 0.045, 0);
      tone(523, 523, 0.07, 'sawtooth', 0.045, 0.085);
      tone(440, 392, 0.14, 'sawtooth', 0.05, 0.17);
    },
    rebuttal: function () {
      tone(523, 523, 0.06, 'square', 0.05, 0);
      tone(659, 659, 0.06, 'square', 0.05, 0.055);
      tone(784, 784, 0.06, 'square', 0.05, 0.11);
      tone(1046, 1175, 0.15, 'square', 0.055, 0.165);
    },
    heart: function () {
      tone(440, 260, 0.1, 'triangle', 0.06, 0);
      tone(660, 880, 0.12, 'triangle', 0.05, 0.08);
    },
    crash: function () {
      noiseBurst(0.16, 0.09);
      tone(210, 65, 0.22, 'sawtooth', 0.065);
    }
  };

  // --- Game state ---
  var colors = {};
  var W = 320;
  var scale = 2;
  var state = 'ready';      // ready | running | paused | over
  var dino = { y: 0, prevY: 0, vy: 0, grounded: true, ducking: false, fastFall: false };
  var obstacles = [];
  var alerts = [];          // right-edge ! telegraphs for sniper drones
  var items = [];           // stars & floating shields
  var particles = [];
  var popups = [];          // floating canvas pixel text popups
  var ghosts = [];          // speed / fast-fall afterimages
  var clouds = [];
  var windLines = [];
  var boss = null;          // active Reviewer 2 boss encounter
  var nextBossScore = 480;

  var speed = 0;
  var distance = 0;
  var points = 0;
  var bonus = 0;
  var elapsed = 0;
  var nextGap = 0;
  var charges = 0;
  var shieldMeter = 0;
  var shieldLeft = 0;
  var hearts = 0;
  var invulnerable = 0;
  var currentLevel = 0;
  var tipUntil = 0;
  var lastPattern = '';

  var combo = 1;
  var comboHits = 0;
  var comboTimer = 0;
  var stompChain = 0;
  var runStats = { maxCombo: 1, stomps: 0, rebuttals: 0, stars: 0 };

  var hitstop = 0;
  var shakeTime = 0;
  var shakeMag = 0;

  var holding = false;
  var duckHeld = false;
  var bufferedAt = -1;
  var overAt = 0;
  var bestNormal = 0;
  var bestHard = 0;
  var hardMode = false;
  var raf = 0;
  var last = 0;
  var lastMilestone = 0;
  var skin = 'dino';
  var rolling = false;
  var idleSince = performance.now();
  var night = false;
  var stars = [];
  var touchStartY = null;
  var touchSwipedDown = false;

  try { bestNormal = parseInt(localStorage.getItem(BEST_KEY), 10) || 0; } catch (e) { bestNormal = 0; }
  try { bestHard = parseInt(localStorage.getItem(BEST_HARD_KEY), 10) || 0; } catch (e) { bestHard = 0; }
  try { var savedSkin = localStorage.getItem(SKIN_KEY); if (SKINS[savedSkin]) skin = savedSkin; } catch (e) { /* keep dino */ }
  try { hardMode = localStorage.getItem(MODE_KEY) === '1'; } catch (e) { hardMode = false; }

  function getBest() { return hardMode ? bestHard : bestNormal; }
  function setBest(val) {
    if (hardMode) {
      bestHard = val;
      try { localStorage.setItem(BEST_HARD_KEY, String(val)); } catch (e) { /* ignore */ }
    } else {
      bestNormal = val;
      try { localStorage.setItem(BEST_KEY, String(val)); } catch (e) { /* ignore */ }
    }
  }

  function isNight() {
    var h = new Date().getHours();
    return /[?&]night\b/.test(location.search) || h >= 23 || h < 5;
  }

  function readyText() { return night ? T.night : T.start; }
  function toast(text) { setMessage(text); tipUntil = elapsed + 2.0; }
  function pad(n) { return ('00000' + Math.floor(n)).slice(-5); }
  function score() { return Math.floor(points) + Math.floor(bonus); }

  // Faster early ramp: 0, 120, 280, 480, 720, 1000, 1320...
  function levelStart(n) { return 100 * n + 20 * n * n; }
  function level() {
    var s = score();
    var n = 0;
    while (levelStart(n + 1) <= s) n++;
    return n;
  }
  function levelProgress(n) { return (score() - levelStart(n)) / (levelStart(n + 1) - levelStart(n)); }
  function tier() { return level() + (hardMode ? 2 : 0); }

  function readColors() {
    var css = getComputedStyle(document.documentElement);
    ['paper', 'panel', 'ink', 'muted', 'rule', 'accent', 'selection'].forEach(function (name) {
      colors[name] = night ? NIGHT[name] : css.getPropertyValue('--' + name).trim() || '#888';
    });
    stage.classList.toggle('is-night', night);
    drawDie();
    draw();
  }

  function resize() {
    var width = stage.clientWidth;
    scale = width >= 720 ? 3 : 2;
    W = Math.ceil(width / scale);
    canvas.width = W;
    canvas.height = H;
    canvas.style.width = W * scale + 'px';
    canvas.style.height = H * scale + 'px';
    ctx.imageSmoothingEnabled = false;
    stars = [];
    for (var i = 0; i < W / 9; i++) {
      stars.push({ x: Math.floor(Math.random() * W), y: 3 + Math.floor(Math.random() * 40), phase: Math.random() * 6 });
    }
    draw();
  }

  function setMessage(text) {
    message.textContent = text;
    message.hidden = !text;
  }

  function shake(mag, dur) {
    shakeMag = Math.max(shakeMag, mag);
    shakeTime = Math.max(shakeTime, dur);
  }

  function addPopup(text, x, y, accent) {
    var upper = String(text).toUpperCase();
    var tw = upper.length * 4;
    popups.push({
      text: upper,
      x: Math.max(4, Math.min(W - tw - 4, x)),
      y: Math.max(12, y),
      vy: -22,
      life: 0.72,
      maxLife: 0.72,
      accent: !!accent
    });
  }

  function spawnDust(x, y, count, spreadY) {
    for (var i = 0; i < count; i++) {
      particles.push({
        x: x + Math.random() * 8 - 4,
        y: y - Math.random() * (spreadY || 3),
        vx: -20 + Math.random() * 60,
        vy: -15 - Math.random() * 55,
        life: 0.25 + Math.random() * 0.22,
        color: i % 2 ? colors.muted : colors.ink
      });
    }
  }

  function addCombo(meterAdd) {
    comboHits++;
    comboTimer = COMBO_DURATION;
    var nextCombo = comboHits >= 14 ? 5 : comboHits >= 9 ? 4 : comboHits >= 5 ? 3 : comboHits >= 2 ? 2 : 1;
    if (nextCombo > combo) {
      combo = nextCombo;
      if (combo > runStats.maxCombo) runStats.maxCombo = combo;
      if (comboEl) {
        comboEl.classList.remove('is-bump');
        void comboEl.offsetWidth;
        comboEl.classList.add('is-bump');
      }
    }
    if (meterAdd && charges < MAX_CHARGES) {
      shieldMeter += meterAdd;
      if (shieldMeter >= SHIELD_METER_MAX) {
        shieldMeter -= SHIELD_METER_MAX;
        charges = Math.min(MAX_CHARGES, charges + 1);
        flash(chargesEl);
        sfx.shieldGet();
        addPopup('SHIELD+1', DINO_X + 6, GROUND - 34, true);
        if (!boss) toast(T.shieldReady);
      }
    }
  }

  function resetCombo() {
    combo = 1;
    comboHits = 0;
    comboTimer = 0;
  }

  function awardBonus(base, label, x, y, accent) {
    var mult = combo * (hardMode ? HARD_MULTIPLIER : 1);
    var gained = Math.round(base * mult);
    bonus += gained;
    if (label) addPopup(label + ' +' + gained, x, y, accent);
    else addPopup('+' + gained, x, y, accent);
    return gained;
  }

  function reset() {
    dino.y = 0; dino.prevY = 0; dino.vy = 0;
    dino.grounded = true; dino.ducking = false; dino.fastFall = false;
    obstacles = [];
    alerts = [];
    items = [];
    particles = [];
    popups = [];
    ghosts = [];
    windLines = [];
    boss = null;
    nextBossScore = hardMode ? 320 : 480;
    speed = hardMode ? 192 : 142;
    distance = 0;
    points = 0;
    bonus = 0;
    hearts = skin === 'capy' ? 1 : 0;
    invulnerable = 0;
    elapsed = 0;
    nextGap = W * 0.45;
    charges = 0;
    shieldMeter = 0;
    shieldLeft = 0;
    currentLevel = 0;
    tipUntil = 0;
    lastPattern = '';
    lastMilestone = 0;
    resetCombo();
    stompChain = 0;
    runStats = { maxCombo: 1, stomps: 0, rebuttals: 0, stars: 0 };
    hitstop = 0;
    shakeTime = 0;
    shakeMag = 0;
    clouds = [];
    for (var i = 0; i < 4; i++) clouds.push({ x: Math.random() * W, y: 10 + Math.random() * 38 });
  }

  function start() {
    if (state === 'over' && performance.now() - overAt < 380) return;
    ensureAudio();
    if (state !== 'paused') {
      reset();
      if (isNight() !== night) { night = !night; readColors(); }
    }
    state = 'running';
    setMessage('');
    last = performance.now();
    updateHud();
    if (!raf) raf = requestAnimationFrame(loop);
  }

  function pause() {
    if (state !== 'running') return;
    state = 'paused';
    holding = false;
    duckHeld = false;
    tipUntil = 0;
    setMessage(T.paused);
    updateHud();
  }

  function crash(o) {
    state = 'over';
    overAt = performance.now();
    holding = false;
    duckHeld = false;
    sfx.crash();
    shake(3.5, 0.25);
    var s = score();
    var byReviewer = o && (o.type === 'r2' || o.type === 'dart');
    var lead = byReviewer ? T.majorRevision : '';
    var again = byReviewer ? T.revise : T.again;
    var statsLine = '\n' + T.summary(runStats);
    if (s > getBest()) {
      setBest(s);
      setMessage(lead + T.best(s) + again + statsLine);
    } else {
      setMessage((lead || T.oops) + again + statsLine);
    }
    updateHud();
  }

  function pickSkin() {
    var ticket = Math.random() * 100;
    var names = Object.keys(SKINS);
    for (var i = 0; i < names.length; i++) {
      ticket -= SKINS[names[i]].weight;
      if (ticket < 0) return names[i];
    }
    return names[0];
  }

  function rollSkin() {
    if (rolling) return;
    ensureAudio();
    rolling = true;
    skinBtn.classList.add('is-rolling');
    var flips = setInterval(function () { drawDie(1 + Math.floor(Math.random() * 6)); }, 80);
    setTimeout(function () {
      clearInterval(flips);
      rolling = false;
      skinBtn.classList.remove('is-rolling');
      var next = pickSkin();
      var same = next === skin;
      skin = next;
      drawDie(1 + Math.floor(Math.random() * 6));
      try { localStorage.setItem(SKIN_KEY, skin); } catch (e) { /* ignore */ }
      var look = SKINS[skin];
      var label = T.skins[skin];
      var lucky = look.weight <= 1 ? '✦✦ ' : look.weight <= 5 ? '★ ' : '';
      var text = lucky + label[1] + ' · ' + label[0] + (same ? T.repeat : look.weight <= 1 ? T.bang + T.bang : lucky ? T.bang : '');
      if (look.weight <= 5) sfx.shieldGet(); else sfx.star(2);
      showSkinNotice(text);
      updateHud();
    }, ROLL_MS);
  }

  function showSkinNotice(text) {
    if (state === 'running') { toast(text); return; }
    setMessage(text);
    var shown = state;
    setTimeout(function () { if (state === shown && state === 'ready') setMessage(readyText()); }, 2200);
    draw();
  }

  function toggleMode() {
    ensureAudio();
    hardMode = !hardMode;
    try { localStorage.setItem(MODE_KEY, hardMode ? '1' : '0'); } catch (e) { /* ignore */ }
    sfx.star(hardMode ? 4 : 1);
    if (state === 'running' || state === 'paused') {
      reset();
      state = 'ready';
    }
    setMessage(hardMode ? T.modeSwitchedHard : T.modeSwitchedNormal);
    var shown = state;
    setTimeout(function () { if (state === shown && state === 'ready') setMessage(readyText()); }, 1800);
    updateHud();
    draw();
  }

  function toggleMute() {
    muted = !muted;
    try { localStorage.setItem(MUTE_KEY, muted ? '1' : '0'); } catch (e) { /* ignore */ }
    if (!muted) sfx.star(2);
    updateHud();
  }

  function pressJump() {
    holding = true;
    if (state !== 'running') { start(); return; }
    if (dino.grounded) jump();
    else bufferedAt = performance.now();
  }

  function releaseJump() {
    holding = false;
    if (state === 'running' && dino.vy < -CUT_SPEED) dino.vy = -CUT_SPEED;
  }

  function jump() {
    dino.ducking = false;
    dino.fastFall = false;
    dino.vy = -JUMP_SPEED;
    dino.grounded = false;
    bufferedAt = -1;
    stompChain = 0;
    sfx.jump();
    spawnDust(DINO_X + 10, GROUND, 5, 2);
  }

  function pressDuck() {
    duckHeld = true;
    if (state !== 'running') return;
    if (!dino.grounded) {
      if (!dino.fastFall) {
        dino.fastFall = true;
        dino.vy = Math.max(dino.vy, FAST_FALL_SPEED);
        sfx.slam();
      }
    } else if (!dino.ducking) {
      dino.ducking = true;
      sfx.duck();
      spawnDust(DINO_X + 8, GROUND, 3, 2);
    }
  }

  function releaseDuck() {
    duckHeld = false;
    if (dino.grounded) dino.ducking = false;
  }

  function activateShield() {
    if (state !== 'running' || charges === 0 || shieldLeft > 0) return;
    charges--;
    shieldLeft = SHIELD_SECONDS;
    sfx.shieldOn();
    shake(1.5, 0.12);
    updateHud();
  }

  // --- Obstacle & collectible constructors ---
  function groundObs(type, x) {
    var size = { crate: [10, 10], crates: [20, 10], cone: [8, 14], stack: [10, 20] }[type];
    return { type: type, x: x, w: size[0], h: size[1], y: GROUND - size[1], vx: 0 };
  }

  function droneObs(lane, x, t) {
    // lane: 'low' (jump/stomp), 'mid' (duck OR jump/stomp), 'high' (ceiling; stay low or high-stomp)
    var y = lane === 'high' ? GROUND - 31 : lane === 'mid' ? GROUND - 18 : GROUND - 11;
    var h = lane === 'mid' ? 8 : 7;
    var bob = (t >= 3 && lane !== 'mid') ? (lane === 'high' ? 2.5 : Math.min(5, 2.5 + (t - 3) * 0.4)) : 0;
    return {
      type: 'drone', lane: lane, high: lane === 'high', stompable: true,
      x: x, w: 14, h: h, y: y, baseY: y, bob: bob, phase: Math.random() * 6, vx: 0
    };
  }

  function bouncerObs(x, t) {
    var amp = 16 + Math.min(10, t * 1.5);
    return {
      type: 'bouncer', x: x, w: 9, h: 9, y: GROUND - 9,
      amp: amp, freq: 4.2 + Math.min(1.8, t * 0.2), phase: Math.random() * Math.PI, vx: 18 + Math.min(35, t * 4)
    };
  }

  function scheduleSniper(lane, delay, extraVx) {
    var y = lane === 'mid' ? GROUND - 18 : GROUND - 11;
    alerts.push({
      lane: lane, y: y, timer: delay || (hardMode ? 0.36 : 0.44),
      maxTimer: delay || (hardMode ? 0.36 : 0.44),
      vx: extraVx || (hardMode ? 190 : 155)
    });
    sfx.warn();
  }

  function addStar(x, y) {
    items.push({ kind: 'star', x: x, y: y, baseY: y, w: 5, h: 5, phase: Math.random() * 6 });
  }

  function addStarArc(cx, peakY, count, spread) {
    for (var i = 0; i < count; i++) {
      var u = count === 1 ? 0 : (i / (count - 1)) * 2 - 1;
      addStar(cx + u * spread, peakY + u * u * 10);
    }
  }

  function addShieldItem(x, y) {
    items.push({ kind: 'shield', x: x, y: y, baseY: y, w: SHIELD_SPRITE[0].length, h: SHIELD_SPRITE.length, phase: Math.random() * 6 });
  }

  function pick(list) { return list[Math.floor(Math.random() * list.length)]; }

  // --- Reviewer 2 Boss Encounter ---
  function startBoss() {
    boss = {
      phase: 'enter',      // enter | hover | telegraph | charge
      x: W + 24,
      y: GROUND - 34,
      w: 22,
      h: 10,
      timer: 0,
      shotsLeft: hardMode ? 4 : 3,
      lastLane: Math.random() < 0.5 ? 'low' : 'mid',
      aimY: GROUND - 18
    };
    sfx.r2In();
    toast(T.r2Incoming);
    addPopup('R2 RAID!', W * 0.52, 24, true);
  }

  function updateBoss(dt) {
    if (!boss) return;
    var targetX = W - 36;
    if (boss.phase === 'enter') {
      boss.x += (targetX - boss.x) * Math.min(1, dt * 6);
      boss.y = GROUND - 36 + Math.sin(elapsed * 5) * 6;
      if (Math.abs(boss.x - targetX) < 1.5) {
        boss.x = targetX;
        boss.phase = 'hover';
        boss.timer = hardMode ? 0.52 : 0.65;
      }
      return;
    }
    if (boss.phase === 'hover') {
      boss.y = GROUND - 34 + Math.sin(elapsed * 4.5) * 8;
      boss.timer -= dt;
      if (boss.timer <= 0) {
        if (boss.shotsLeft > 0) {
          boss.lastLane = boss.lastLane === 'low' ? 'mid' : (Math.random() < 0.7 ? 'low' : 'mid');
          boss.aimY = boss.lastLane === 'mid' ? GROUND - 18 : GROUND - 11;
          boss.phase = 'telegraph';
          boss.timer = hardMode ? 0.30 : 0.36;
          sfx.warn();
        } else {
          boss.phase = 'charge_prep';
          boss.aimY = GROUND - 16;
          boss.timer = 0.40;
          sfx.warn();
        }
      }
      return;
    }
    if (boss.phase === 'telegraph') {
      boss.y += (boss.aimY - boss.y) * Math.min(1, dt * 16);
      boss.timer -= dt;
      if (boss.timer <= 0) {
        obstacles.push({
          type: 'dart', lane: boss.lastLane, stompable: false,
          x: boss.x - 6, y: boss.aimY + 1, w: 12, h: 6,
          vx: hardMode ? 145 : 115
        });
        boss.shotsLeft--;
        boss.phase = 'hover';
        boss.timer = hardMode ? 0.44 : 0.56;
      }
      return;
    }
    if (boss.phase === 'charge_prep') {
      boss.y += (boss.aimY - boss.y) * Math.min(1, dt * 14);
      boss.timer -= dt;
      if (boss.timer <= 0) {
        // Convert boss into a stompable charging R2 obstacle!
        obstacles.push({
          type: 'r2', lane: 'mid', stompable: true,
          x: boss.x, y: GROUND - 17, w: 22, h: 10,
          vx: hardMode ? 85 : 55
        });
        boss = null;
        nextBossScore = score() + (hardMode ? 480 : 620);
        nextGap = W * 0.65;
      }
    }
  }

  // --- Handcrafted Pattern Spawner ---
  function spawn() {
    if (boss) return;
    if (score() >= nextBossScore && !alerts.length && !obstacles.some(function (o) { return o.type === 'r2' || o.type === 'dart'; })) {
      startBoss();
      return;
    }

    var t = tier();
    var x = W + 6;
    var group = [];
    var pool = ['ground', 'mid_duck', 'double_ground'];
    if (t >= 1) pool.push('hop_duck', 'duck_hop', 'stomp_pair', 'row');
    if (t >= 2) pool.push('sniper', 'bouncer', 'stomp_ladder', 'ceiling_squeeze');
    if (t >= 3) pool.push('gauntlet', 'hop_duck', 'sniper', 'stomp_ladder');
    if (t >= 4) pool.push('double_sniper', 'gauntlet', 'bouncer');

    var pattern = pick(pool);
    if (pattern === lastPattern && pool.length > 2) pattern = pick(pool);
    lastPattern = pattern;

    var i, gapStep;
    if (pattern === 'ground') {
      var gType = pick(t >= 1 ? ['crate', 'crates', 'cone', 'stack'] : ['crate', 'crates', 'cone']);
      var g = groundObs(gType, x);
      group.push(g);
      if (Math.random() < 0.7) addStarArc(x + g.w / 2, g.y - 20, 3, 14);
    } else if (pattern === 'double_ground') {
      var g1 = groundObs(pick(['crate', 'cone']), x);
      var dStep = Math.round(speed * 0.34 + 22);
      var g2 = groundObs(pick(['crate', 'cone', 'stack']), x + g1.w + dStep);
      group.push(g1, g2);
      addStar(x + g1.w / 2, g1.y - 18);
      addStar(g2.x + g2.w / 2, g2.y - 18);
    } else if (pattern === 'mid_duck') {
      var md = droneObs('mid', x, t);
      group.push(md);
      // 3 tempting stars tucked right underneath -> rewards ducking!
      for (i = 0; i < 3; i++) addStar(x - 4 + i * 10, GROUND - 6);
    } else if (pattern === 'hop_duck') {
      // Jump crate -> fast-fall & duck under mid drone!
      var hd1 = groundObs(pick(['crate', 'cone']), x);
      gapStep = Math.round(speed * (hardMode ? 0.42 : 0.48) + 28);
      var hd2 = droneObs('mid', x + hd1.w + gapStep, t);
      group.push(hd1, hd2);
      addStar(x + hd1.w / 2, hd1.y - 18);
      addStar(hd2.x + 4, GROUND - 6);
      addStar(hd2.x + 12, GROUND - 6);
    } else if (pattern === 'duck_hop') {
      // Duck under mid drone -> instant jump over cone/crate!
      var dh1 = droneObs('mid', x, t);
      gapStep = Math.round(speed * (hardMode ? 0.38 : 0.44) + 24);
      var dh2 = groundObs(pick(['crate', 'cone']), x + dh1.w + gapStep);
      group.push(dh1, dh2);
      addStar(x + 4, GROUND - 6);
      addStarArc(dh2.x + dh2.w / 2, dh2.y - 18, 2, 8);
    } else if (pattern === 'stomp_pair') {
      // Two drones positioned for a super satisfying double-stomp bounce chain!
      var spStep = Math.round(speed * 0.36 + 22);
      var s1 = droneObs('low', x, t);
      var s2 = droneObs(Math.random() < 0.5 ? 'mid' : 'high', x + spStep, t);
      group.push(s1, s2);
      addStar(s1.x + 5, s1.y - 14);
      addStar(s2.x + 5, s2.y - 14);
    } else if (pattern === 'stomp_ladder') {
      // 3 ascending drones: chain-stomp all 3 for massive combo!
      var lStep = Math.round(speed * 0.35 + 22);
      var d1 = droneObs('low', x, t);
      var d2 = droneObs('mid', x + lStep, t);
      var d3 = droneObs('high', x + lStep * 2, t);
      group.push(d1, d2, d3);
      addStar(d1.x + 5, d1.y - 13);
      addStar(d2.x + 5, d2.y - 13);
      addStar(d3.x + 5, d3.y - 13);
    } else if (pattern === 'row') {
      var count = 2 + (t >= 3 && Math.random() < 0.5 ? 1 : 0);
      var cx = x;
      for (i = 0; i < count; i++) {
        var rObs = groundObs(Math.random() < 0.55 ? 'crate' : 'cone', cx);
        group.push(rObs);
        cx += rObs.w + Math.round(speed * 0.28 + 18 + Math.random() * 8);
      }
      addStarArc(x + (cx - x) * 0.42, GROUND - 34, 3, 18);
    } else if (pattern === 'ceiling_squeeze') {
      // High ceiling drone right over ground, followed by a low cone -> punishes panic full jumps!
      var ceil = droneObs('high', x, t);
      var sq = groundObs('cone', x + Math.round(speed * 0.24 + 26));
      group.push(ceil, sq);
      addStar(x + 4, GROUND - 8);
      addStar(sq.x + 3, sq.y - 14);
    } else if (pattern === 'bouncer') {
      var b = bouncerObs(x, t);
      group.push(b);
      addStarArc(x + 12, GROUND - 36, 3, 12);
    } else if (pattern === 'sniper') {
      var sLane = Math.random() < 0.5 ? 'mid' : 'low';
      scheduleSniper(sLane);
      nextGap = speed * (hardMode ? 0.62 : 0.72) + 46;
      return;
    } else if (pattern === 'double_sniper') {
      var firstLane = Math.random() < 0.5 ? 'low' : 'mid';
      scheduleSniper(firstLane, hardMode ? 0.36 : 0.44);
      scheduleSniper(firstLane === 'low' ? 'mid' : 'low', hardMode ? 0.88 : 1.02);
      nextGap = speed * (hardMode ? 1.15 : 1.32) + 64;
      return;
    } else if (pattern === 'gauntlet') {
      // 3-beat rhythmic gauntlet alternating jump & duck
      gapStep = Math.round(speed * (hardMode ? 0.40 : 0.46) + 26);
      var beats = Math.random() < 0.5 ? ['cone', 'mid', 'stack'] : ['mid', 'low', 'mid'];
      for (i = 0; i < beats.length; i++) {
        var bx = x + i * gapStep;
        if (beats[i] === 'mid' || beats[i] === 'low') group.push(droneObs(beats[i], bx, t));
        else group.push(groundObs(beats[i], bx));
        if (beats[i] === 'mid') addStar(bx + 4, GROUND - 6);
        else addStar(bx + 4, GROUND - 28);
      }
    }

    group.forEach(function (o) { obstacles.push(o); });
    var lastOne = group[group.length - 1];
    var span = lastOne.x + lastOne.w - x;
    var baseGap = speed * Math.max(0.32, 0.58 - 0.032 * t) + 26;
    if (hardMode) baseGap *= 0.85;
    nextGap = span + baseGap * (0.85 + Math.random() * 0.45);

    // Occasional high-altitude Shield pickup in the gap (only if below max charges)
    if (t >= 1 && charges < MAX_CHARGES && !items.some(function (it) { return it.kind === 'shield'; }) && Math.random() < 0.14) {
      var sy = GROUND - 50 - Math.floor(Math.random() * 10);
      addShieldItem(x + span + (nextGap - span) * 0.45, sy);
    }
  }

  // --- Hitbox & Collision ---
  function playerBox() {
    var inset = SKINS[skin].hit;
    if (dino.grounded && dino.ducking) {
      return {
        l: DINO_X + inset[0] - 1,
        r: DINO_X + DINO_W - inset[1] + 1,
        t: GROUND - 8,
        b: GROUND
      };
    }
    var top = GROUND - DINO_H + dino.y;
    return {
      l: DINO_X + inset[0],
      r: DINO_X + DINO_W - inset[1],
      t: top + inset[2],
      b: GROUND + dino.y
    };
  }

  function hits(o) {
    var b = playerBox();
    return b.l < o.x + o.w - 1 && b.r > o.x + 1 && b.t < o.y + o.h - 1 && b.b > o.y + 1;
  }

  function isStomp(o) {
    if (!o.stompable || dino.grounded || dino.vy <= 0) return false;
    var prevFeet = GROUND + dino.prevY;
    var feet = GROUND + dino.y;
    var horiz = DINO_X + 2 < o.x + o.w && DINO_X + DINO_W - 2 > o.x;
    var thresh = dino.fastFall ? 0.85 : 0.68;
    return horiz && prevFeet <= o.y + o.h * thresh && feet >= o.y - 1;
  }

  function touchesItem(it) {
    var b = playerBox();
    return b.l - 3 < it.x + it.w && b.r + 3 > it.x && b.t - 3 < it.y + it.h && b.b + 2 > it.y;
  }

  function burstObstacle(o, count, goldAccent) {
    var n = count || 12;
    for (var i = 0; i < n; i++) {
      particles.push({
        x: o.x + Math.random() * o.w, y: o.y + Math.random() * o.h,
        vx: 30 + Math.random() * 140, vy: -60 - Math.random() * 145,
        life: 0.45 + Math.random() * 0.4,
        color: goldAccent ? (i % 2 ? GOLD.h : GOLD.y) : (i % 3 ? colors.ink : colors.accent)
      });
    }
  }

  function performStomp(o) {
    stompChain++;
    runStats.stomps++;
    dino.vy = holding ? -STOMP_HOLD_BOUNCE : -STOMP_BOUNCE;
    dino.fastFall = false;
    dino.grounded = false;
    hitstop = 0.032;
    shake(2.2, 0.14);
    burstObstacle(o, o.type === 'r2' ? 20 : 12, o.type === 'r2');

    if (o.type === 'r2') {
      runStats.rebuttals++;
      addCombo(4);
      var pts = awardBonus(R2_STOMP_BONUS, 'REBUTTAL', o.x, o.y - 10, true);
      sfx.rebuttal();
      toast(T.rebuttal + pts);
    } else {
      addCombo(2);
      var chainLabel = stompChain > 1 ? ('STOMP X' + stompChain) : 'STOMP';
      awardBonus(STOMP_BONUS + (stompChain - 1) * 10, chainLabel, o.x, o.y - 10, true);
      sfx.stomp(stompChain);
    }
  }

  function performSmash(o) {
    hitstop = 0.025;
    shake(2.0, 0.12);
    burstObstacle(o, o.type === 'r2' ? 22 : 12, o.type === 'r2');
    if (o.type === 'r2') {
      runStats.rebuttals++;
      addCombo(4);
      var pts = awardBonus(R2_ACCEPT_BONUS, 'ACCEPT!', o.x, o.y - 10, true);
      sfx.rebuttal();
      toast(T.accepted + pts);
    } else {
      addCombo(1);
      awardBonus(SMASH_BONUS, 'SMASH', o.x, o.y - 8, true);
      sfx.smash();
    }
  }

  // --- Main Update Loop ---
  function update(dt) {
    if (hitstop > 0) {
      hitstop = Math.max(0, hitstop - dt);
      return;
    }
    if (shakeTime > 0) {
      shakeTime = Math.max(0, shakeTime - dt);
      if (shakeTime <= 0) shakeMag = 0;
    }

    elapsed += dt;
    var lv = level();
    var baseSpeed = hardMode ? 192 : 142;
    var rampPerLv = hardMode ? 28 : 24;
    var maxSpd = hardMode ? 470 : 420;
    var target = Math.min(maxSpd, baseSpeed + rampPerLv * (lv + levelProgress(lv)));
    speed += Math.max(-50 * dt, Math.min(55 * dt, target - speed));

    var dx = speed * dt;
    distance += dx;
    var distMult = (skin === 'capy' ? CAPY_MULTIPLIER : 1) * (hardMode ? HARD_MULTIPLIER : 1) * (1 + (combo - 1) * 0.12);
    points += (dx / 8) * distMult;

    if (invulnerable > 0) invulnerable = Math.max(0, invulnerable - dt);
    if (shieldLeft > 0) shieldLeft = Math.max(0, shieldLeft - dt);

    if (comboTimer > 0) {
      comboTimer -= dt;
      if (comboTimer <= 0) resetCombo();
    }

    // Visual sparkles & speed trails
    if (skin === 'capy' && Math.random() < dt * 10) {
      particles.push({
        x: DINO_X + 2 + Math.random() * 16, y: GROUND - DINO_H + dino.y + 6 + Math.random() * 10,
        vx: speed * 0.75, vy: -35 - Math.random() * 40, life: 0.45, color: Math.random() < 0.5 ? GOLD.h : GOLD.y
      });
    }
    if (dino.grounded && dino.ducking && Math.random() < dt * 18) {
      particles.push({
        x: DINO_X + 4, y: GROUND - 1, vx: -20, vy: -10 - Math.random() * 25, life: 0.22, color: colors.muted
      });
    }
    if ((dino.fastFall || shieldLeft > 0 || combo >= 4) && Math.random() < dt * 26) {
      ghosts.push({
        x: DINO_X, y: dino.y, ducking: dino.grounded && dino.ducking,
        life: 0.14, maxLife: 0.14
      });
    }
    if (speed > 210 && Math.random() < dt * ((speed - 190) / 14)) {
      windLines.push({ x: W + 4, y: 12 + Math.random() * (GROUND - 20), len: 6 + Math.floor(Math.random() * 12), life: 0.6 });
    }

    // Player physics
    dino.prevY = dino.y;
    if (!dino.grounded) {
      var g = (holding && dino.vy < 0) ? HOLD_GRAVITY : GRAVITY;
      dino.vy += g * dt;
      dino.y += dino.vy * dt;
      if (dino.y >= 0) {
        var wasFast = dino.fastFall;
        dino.y = 0; dino.vy = 0; dino.grounded = true; dino.fastFall = false;
        stompChain = 0;
        if (wasFast) {
          shake(1.6, 0.09);
          sfx.land();
          spawnDust(DINO_X + 10, GROUND, 8, 3);
        } else {
          spawnDust(DINO_X + 10, GROUND, 3, 2);
        }
        if (bufferedAt > 0 && performance.now() - bufferedAt < BUFFER_MS) {
          jump();
        } else if (duckHeld) {
          dino.ducking = true;
        }
      }
    } else {
      dino.ducking = duckHeld;
    }

    // Update alerts (sniper drone telegraphs)
    for (var a = alerts.length - 1; a >= 0; a--) {
      var al = alerts[a];
      al.timer -= dt;
      if (al.timer <= 0) {
        var sd = droneObs(al.lane, W + 2, tier());
        sd.vx = al.vx;
        sd.bob = 0;
        sd.sniper = true;
        obstacles.push(sd);
        alerts.splice(a, 1);
      }
    }

    // Update boss
    updateBoss(dt);

    // Update obstacles
    for (var i = obstacles.length - 1; i >= 0; i--) {
      var o = obstacles[i];
      o.x -= dx + (o.vx || 0) * dt;
      if (o.bob) o.y = o.baseY + Math.round(Math.sin(elapsed * 4.5 + o.phase) * o.bob);
      if (o.type === 'bouncer') {
        o.y = GROUND - o.h - Math.round(Math.abs(Math.sin(elapsed * o.freq + o.phase)) * o.amp);
      }

      // Close-call & Duck-under skill detection once obstacle passes player center
      if (!o.checkedPass && o.x + o.w < DINO_X + 8) {
        o.checkedPass = true;
        if (o.type === 'r2') {
          runStats.rebuttals++;
          addCombo(3);
          var rPts = awardBonus(R2_DODGE_BONUS, 'REBUTTAL', DINO_X + 8, GROUND - 34, true);
          sfx.rebuttal();
          toast(T.rebuttal + rPts);
        } else if ((o.lane === 'mid' || (o.type === 'dart' && o.lane === 'mid')) && dino.grounded && dino.ducking) {
          addCombo(1);
          awardBonus(DUCK_BONUS, 'DUCK', DINO_X + 10, GROUND - 20, false);
          sfx.close(combo);
        } else if (o.lane !== 'high' && !dino.grounded) {
          var feet = GROUND + dino.y;
          var clearance = o.y - feet;
          if (clearance >= -2 && clearance <= 9) {
            addCombo(1);
            awardBonus(CLOSE_BONUS, 'CLOSE', DINO_X + 10, feet - 16, true);
            sfx.close(combo);
          }
        }
      }

      if (o.x + o.w < -16) obstacles.splice(i, 1);
    }

    if (!boss) {
      nextGap -= dx;
      if (nextGap <= 0) spawn();
    }

    // Update items (stars & floating shields)
    for (var k = items.length - 1; k >= 0; k--) {
      var it = items[k];
      it.x -= dx;
      it.y = it.baseY + Math.round(Math.sin(elapsed * 6 + it.phase) * 2);
      if (touchesItem(it)) {
        items.splice(k, 1);
        if (it.kind === 'shield') {
          charges = Math.min(MAX_CHARGES, charges + 1);
          flash(chargesEl);
          sfx.shieldGet();
          addPopup('SHIELD!', it.x, it.y - 6, true);
        } else {
          runStats.stars++;
          addCombo(1);
          awardBonus(STAR_BONUS, null, it.x, it.y - 6, false);
          sfx.star(combo);
          for (var sp = 0; sp < 4; sp++) {
            particles.push({
              x: it.x + 2, y: it.y + 2,
              vx: (Math.random() - 0.5) * 70, vy: -30 - Math.random() * 50,
              life: 0.28, color: sp % 2 ? colors.accent : colors.ink
            });
          }
        }
      } else if (it.x + it.w < -4) {
        items.splice(k, 1);
      }
    }

    // Update particles, popups, ghosts, wind, clouds
    for (var p = particles.length - 1; p >= 0; p--) {
      var pt = particles[p];
      pt.vy += GRAVITY * 0.4 * dt;
      pt.x += (pt.vx - speed * 0.65) * dt;
      pt.y += pt.vy * dt;
      pt.life -= dt;
      if (pt.life <= 0 || pt.y > H) particles.splice(p, 1);
    }
    for (var pp = popups.length - 1; pp >= 0; pp--) {
      var pop = popups[pp];
      pop.y += pop.vy * dt;
      pop.life -= dt;
      if (pop.life <= 0) popups.splice(pp, 1);
    }
    for (var gh = ghosts.length - 1; gh >= 0; gh--) {
      ghosts[gh].x -= dx * 0.7;
      ghosts[gh].life -= dt;
      if (ghosts[gh].life <= 0) ghosts.splice(gh, 1);
    }
    for (var wl = windLines.length - 1; wl >= 0; wl--) {
      windLines[wl].x -= dx * 1.6;
      windLines[wl].life -= dt;
      if (windLines[wl].life <= 0 || windLines[wl].x + windLines[wl].len < 0) windLines.splice(wl, 1);
    }
    clouds.forEach(function (c) {
      c.x -= dx * 0.15;
      if (c.x < -20) { c.x = W + Math.random() * 40; c.y = 10 + Math.random() * 38; }
    });

    // Collision resolution (stomp checked BEFORE damage!)
    for (var j = obstacles.length - 1; j >= 0; j--) {
      var obs = obstacles[j];
      if (!hits(obs) && !isStomp(obs)) continue;

      if (shieldLeft > 0) {
        performSmash(obstacles.splice(j, 1)[0]);
      } else if (isStomp(obs)) {
        performStomp(obstacles.splice(j, 1)[0]);
      } else if (invulnerable > 0) {
        continue;
      } else if (hearts > 0) {
        hearts--;
        invulnerable = HEART_GRACE;
        resetCombo();
        shake(2.5, 0.16);
        burstObstacle(obstacles.splice(j, 1)[0], 14, true);
        sfx.heart();
        toast(T.heart);
      } else {
        crash(obs);
        return;
      }
    }

    // Milestones & Level ups
    var s = score();
    if (s - lastMilestone >= 100) {
      lastMilestone = s - s % 100;
      flash(scoreEl);
    }
    lv = level();
    if (lv > currentLevel) {
      currentLevel = lv;
      flash(levelEl);
      sfx.level();
      if (!boss) toast('LV ' + (lv + 1) + ' · ' + (T.tips[lv] || T.faster));
    } else if (tipUntil && elapsed > tipUntil) {
      tipUntil = 0;
      setMessage('');
    }
  }

  function flash(el) {
    if (!el) return;
    el.classList.remove('is-milestone');
    void el.offsetWidth;
    el.classList.add('is-milestone');
  }

  function updateHud() {
    scoreEl.textContent = pad(score());
    levelEl.textContent = level() + 1;
    bestEl.textContent = pad(getBest());
    chargesEl.textContent = charges;
    if (shieldBar) {
      var pct = charges >= MAX_CHARGES ? 100 : Math.round((shieldMeter / SHIELD_METER_MAX) * 100);
      shieldBar.style.width = pct + '%';
    }
    if (comboEl) {
      comboEl.hidden = state !== 'running' || combo <= 1;
      comboEl.textContent = '×' + combo;
      comboEl.classList.toggle('is-hot', combo >= 4);
    }
    if (modeBtn) {
      modeBtn.textContent = hardMode ? T.modeHard : T.modeNormal;
      modeBtn.classList.toggle('is-hard', hardMode);
      modeBtn.setAttribute('aria-pressed', String(hardMode));
    }
    if (muteBtn) {
      muteBtn.textContent = muted ? T.sfxOff : T.sfxOn;
      muteBtn.classList.toggle('is-muted', muted);
      muteBtn.setAttribute('aria-pressed', String(muted));
    }
    perkEl.hidden = skin !== 'capy';
    perkEl.textContent = (state === 'ready' || hearts > 0 ? '♥' : '♡') + ' ×' + CAPY_MULTIPLIER;
    shieldBtn.disabled = state !== 'running' || charges === 0 || shieldLeft > 0;
    shieldBtn.classList.toggle('is-active', state === 'running' && shieldLeft > 0);
  }

  // --- Pixel Drawing Helpers ---
  function px(x, y, w, h, color) {
    ctx.fillStyle = color;
    ctx.fillRect(Math.round(x), Math.round(y), w, h);
  }

  function palette() {
    return {
      k: colors.ink, e: colors.ink, '#': colors.accent, b: colors.panel, s: colors.selection, w: colors.paper,
      m: colors.panel, v: colors.ink, o: colors.accent, a: colors.accent, g: colors.muted,
      y: GOLD.y, d: GOLD.d, h: GOLD.h
    };
  }

  function sprite(rows, x, y, target, overrideColor) {
    var map = palette();
    var c2d = target || ctx;
    for (var r = 0; r < rows.length; r++) {
      for (var c = 0; c < rows[r].length; c++) {
        var ch = rows[r][c];
        if (ch === '.') continue;
        c2d.fillStyle = overrideColor || map[ch];
        c2d.fillRect(Math.round(x + c), Math.round(y + r), 1, 1);
      }
    }
  }

  function drawPixelText(text, x, y, color) {
    var cx = Math.round(x);
    var cy = Math.round(y);
    for (var i = 0; i < text.length; i++) {
      var ch = text[i];
      if (ch === ' ') { cx += 3; continue; }
      var g = FONT[ch];
      if (!g) { cx += 3; continue; }
      for (var r = 0; r < g.length; r++) {
        for (var c = 0; c < g[r].length; c++) {
          if (g[r][c] === '#') px(cx + c, cy + r, 1, 1, color);
        }
      }
      cx += 4;
    }
  }

  var PIPS = {
    1: [[5, 5]], 2: [[3, 3], [7, 7]], 3: [[3, 3], [5, 5], [7, 7]],
    4: [[3, 3], [7, 3], [3, 7], [7, 7]], 5: [[3, 3], [7, 3], [5, 5], [3, 7], [7, 7]],
    6: [[3, 3], [7, 3], [3, 5], [7, 5], [3, 7], [7, 7]]
  };
  var dieFace = 5;
  function drawDie(face) {
    dieFace = face || dieFace;
    var c2d = skinIcon.getContext('2d');
    skinIcon.width = 11;
    skinIcon.height = 11;
    c2d.fillStyle = colors.ink;
    c2d.fillRect(1, 0, 9, 11);
    c2d.fillRect(0, 1, 11, 9);
    c2d.fillStyle = colors.panel;
    c2d.fillRect(1, 1, 9, 9);
    c2d.fillStyle = colors.accent;
    PIPS[dieFace].forEach(function (p) { c2d.fillRect(p[0], p[1], 1, 1); });
  }

  function sleeping() { return state === 'ready' && performance.now() - idleSince > SLEEP_MS; }

  function currentDinoFrame() {
    var look = SKINS[skin];
    if (state === 'over') return { rows: look.dead, h: DINO_H };
    if (sleeping()) return { rows: look.sleep, h: DINO_H };
    if (dino.grounded && dino.ducking) {
      return { rows: look.crouch[Math.floor(distance / 8) % 2], h: CROUCH_H };
    }
    if (!dino.grounded) return { rows: look.frames[2], h: DINO_H };
    if (state === 'running') return { rows: look.frames[Math.floor(distance / 9) % 2], h: DINO_H };
    return { rows: look.frames[0], h: DINO_H };
  }

  function drawDino() {
    var look = SKINS[skin];
    // Speed / fast-fall afterimages
    ghosts.forEach(function (g) {
      ctx.save();
      ctx.globalAlpha = 0.28 * (g.life / g.maxLife);
      var rows = g.ducking ? look.crouch[0] : look.frames[2];
      var gh = g.ducking ? CROUCH_H : DINO_H;
      sprite(rows, g.x, GROUND - gh + Math.round(g.y), ctx, colors.accent);
      ctx.restore();
    });

    var cur = currentDinoFrame();
    var top = GROUND - cur.h + Math.round(dino.y);
    if (!(invulnerable > 0 && Math.floor(elapsed * 12) % 2)) sprite(cur.rows, DINO_X, top);

    if (skin === 'robot' && !dino.grounded && state === 'running') {
      var flame = FLAMES[Math.floor(performance.now() / 70) % 2];
      FLAME_X.forEach(function (fx) {
        flame.forEach(function (row, fy) {
          for (var c = 0; c < row.length; c++) {
            if (row[c] !== '.') px(DINO_X + fx + c, top + DINO_H + fy, 1, 1, row[c] === 'w' ? FLAME_CORE : colors.accent);
          }
        });
      });
    }
    if (sleeping()) {
      var t = (performance.now() - idleSince) / 1000;
      for (var z = 0; z < 3; z++) {
        var age = (t * 0.6 + z / 3) % 1;
        var size = 2 + z;
        var zx = DINO_X + 18 + z * 4 + Math.round(age * 4);
        var zy = top - 2 - Math.round(age * 16) - z * 3;
        px(zx, zy, size, 1, colors.muted);
        for (var d = 1; d < size - 1; d++) px(zx + size - 1 - d, zy + d, 1, 1, colors.muted);
        px(zx, zy + size - 1, size, 1, colors.muted);
      }
    }
    if (shieldLeft > 0 && state !== 'over' && (shieldLeft > 0.9 || Math.floor(elapsed * 12) % 2)) {
      var cx = DINO_X + DINO_W / 2;
      var cy = top + cur.h / 2;
      var rx = dino.ducking ? 16 : 15;
      var ry = dino.ducking ? 10 : 13;
      for (var a = 0; a < 20; a++) {
        var angle = a / 20 * Math.PI * 2 + elapsed * 4;
        px(cx + Math.cos(angle) * rx, cy + Math.sin(angle) * ry, 1, 1, a % 2 ? colors.accent : colors.ink);
      }
    }
  }

  function drawR2Body(x, y, w, h, flashing) {
    var turn = Math.floor(elapsed * 22) % 2;
    px(x + (turn ? 0 : 2), y, 6, 1, colors.muted);
    px(x + (turn ? w - 6 : w - 8), y, 6, 1, colors.muted);
    px(x + 3, y + 1, 1, 1, colors.ink);
    px(x + w - 4, y + 1, 1, 1, colors.ink);
    px(x, y + 2, w, h - 2, colors.ink);
    px(x + 1, y + 3, w - 2, h - 4, flashing ? GOLD.y : colors.accent);
    drawPixelText('R2', x + 7, y + 3, colors.paper);
  }

  function drawObstacle(o) {
    var x = Math.round(o.x);
    var y = Math.round(o.y);
    if (o.type === 'r2') {
      drawR2Body(x, y, o.w, o.h, Math.floor(elapsed * 16) % 2 === 0);
      px(x + o.w + 1, y + 4, 5, 1, colors.accent);
      px(x + o.w + 2, y + 6, 4, 1, colors.muted);
      return;
    }
    if (o.type === 'dart') {
      // Sharp red-pen / revision dart
      px(x, y + 2, 2, 2, colors.accent);
      px(x + 2, y + 1, 8, 4, colors.ink);
      px(x + 3, y + 2, 6, 2, colors.accent);
      px(x + 10, y, 2, 2, colors.muted);
      px(x + 10, y + 4, 2, 2, colors.muted);
      return;
    }
    if (o.type === 'bouncer') {
      // Bouncing pixel hazard orb with shadow on ground
      var alt = Math.max(0, GROUND - (y + o.h));
      var sw = Math.max(3, 8 - Math.floor(alt / 5));
      px(x + Math.floor((o.w - sw) / 2), GROUND - 1, sw, 1, colors.muted);
      px(x + 2, y, 5, 9, colors.ink);
      px(x, y + 2, 9, 5, colors.ink);
      px(x + 1, y + 1, 7, 7, colors.ink);
      px(x + 2, y + 2, 5, 5, colors.accent);
      px(x + 3, y + 3, 2, 2, colors.paper);
      return;
    }
    if (o.type === 'cone') {
      for (var r = 0; r < o.h - 2; r++) {
        var half = Math.floor(1 + r * 3 / (o.h - 2));
        px(x + 4 - half, y + r, half * 2, 1, r === 5 || r === 6 ? colors.panel : colors.accent);
      }
      px(x, y + o.h - 2, o.w, 2, colors.ink);
      return;
    }
    if (o.type === 'drone') {
      var spin = Math.floor(elapsed * 22) % 2;
      px(x + (spin ? 0 : 2), y, 5, 1, colors.muted);
      px(x + (spin ? 9 : 7), y, 5, 1, colors.muted);
      px(x + 3, y + 1, 1, 2, colors.ink);
      px(x + 10, y + 1, 1, 2, colors.ink);
      if (o.lane === 'mid') {
        // Distinct winged mid-height swooper: unmistakable "duck or stomp" silhouette
        px(x, y + 3, 14, 4, colors.ink);
        px(x + 1, y + 4, 12, 2, colors.accent);
        px(x + 3, y + 4, 3, 1, colors.paper);
        px(x + 2, y + 7, 2, 1, colors.ink);
        px(x + 10, y + 7, 2, 1, colors.ink);
      } else {
        px(x + 1, y + 3, 12, 3, colors.ink);
        px(x + 6, y + 4, 2, 1, colors.accent);
        px(x + 3, y + 6, 1, 1, colors.ink);
        px(x + 10, y + 6, 1, 1, colors.ink);
      }
      if (o.vx) {
        px(x + 15, y + 3, 5, 1, colors.accent);
        px(x + 16, y + 5, 4, 1, colors.muted);
      }
      return;
    }
    // Crates
    for (var cy = y; cy < y + o.h; cy += 10) {
      for (var cx = x; cx < x + o.w; cx += 10) {
        px(cx, cy, 10, 10, colors.ink);
        px(cx + 1, cy + 1, 8, 8, colors.panel);
        for (var d = 1; d < 9; d++) {
          px(cx + d, cy + d, 1, 1, colors.muted);
          px(cx + 9 - d, cy + d, 1, 1, colors.muted);
        }
      }
    }
  }

  function drawAlerts() {
    var blink = Math.floor(elapsed * 20) % 2 === 0;
    alerts.forEach(function (al) {
      var ax = W - 13;
      var ay = Math.round(al.y);
      px(ax, ay, 9, 9, blink ? colors.accent : colors.ink);
      px(ax + 1, ay + 1, 7, 7, colors.paper);
      drawPixelText('!', ax + 3, ay + 2, colors.accent);
      // Horizontal dotted aim preview line
      for (var lx = ax - 18; lx < ax - 2; lx += 4) px(lx, ay + 4, 2, 1, colors.accent);
    });

    if (boss) {
      var bx = Math.round(boss.x);
      var by = Math.round(boss.y);
      var flashBoss = (boss.phase === 'telegraph' || boss.phase === 'charge_prep') && blink;
      drawR2Body(bx, by, boss.w, boss.h, flashBoss);
      if (boss.phase === 'telegraph' || boss.phase === 'charge_prep') {
        drawPixelText('!', bx - 6, by + 2, colors.accent);
        for (var tlx = bx - 26; tlx < bx - 8; tlx += 4) px(tlx, by + 4, 2, 1, colors.accent);
      }
    }
  }

  function drawSky() {
    var t = performance.now() / 1000;
    stars.forEach(function (s) {
      if (Math.sin(t * 2 + s.phase) > -0.6) px(s.x, s.y, 1, 1, Math.sin(t * 2 + s.phase) > 0.7 ? colors.ink : colors.muted);
    });
    var mx = W - 30;
    for (var y = -6; y <= 6; y++) {
      for (var x = -6; x <= 6; x++) {
        if (x * x + y * y <= 36 && (x - 3) * (x - 3) + (y + 2) * (y + 2) > 30) px(mx + x, 14 + y, 1, 1, colors.ink);
      }
    }
  }

  function drawScenery() {
    if (night) drawSky();
    var offset = distance * 0.25;
    for (var y = 46; y < GROUND; y += 3) {
      var depth = (y - 46) / (GROUND - 46);
      for (var x = (3 - offset % 3) % 3; x < W; x += 3) {
        var wx = x + offset;
        var v = (Math.sin(wx * 0.05) + Math.sin(wx * 0.017 + y * 0.08) + Math.sin((wx + y) * 0.03)) / 6 + 0.5;
        if (v > 1.05 - depth * 0.55) px(x, y, 1, 1, colors.rule);
      }
    }
    clouds.forEach(function (c) {
      px(c.x + 3, c.y, 8, 1, colors.rule);
      px(c.x, c.y + 1, 16, 2, colors.rule);
    });
    windLines.forEach(function (wl) {
      px(wl.x, wl.y, wl.len, 1, colors.rule);
    });
    px(0, GROUND, W, 1, colors.ink);
    var startCol = Math.floor(distance / 7);
    for (var i = startCol; i * 7 - distance < W; i++) {
      var h = (i * 2654435761) >>> 0;
      if (h % 3 === 0) continue;
      px(i * 7 - distance, GROUND + 3 + h % 10, 1 + (h >> 4) % 2, 1, colors.muted);
    }
  }

  function drawComboBar() {
    if (state !== 'running' || combo <= 1 || comboTimer <= 0) return;
    var ratio = Math.max(0, Math.min(1, comboTimer / COMBO_DURATION));
    var bw = Math.round(W * ratio);
    px(0, H - 2, W, 2, colors.rule);
    px(0, H - 2, bw, 2, combo >= 4 ? GOLD.y : colors.accent);
  }

  function draw() {
    if (!colors.paper) return;
    ctx.save();
    if (shakeTime > 0 && shakeMag > 0) {
      var sx = Math.round((Math.random() * 2 - 1) * shakeMag);
      var sy = Math.round((Math.random() * 2 - 1) * shakeMag);
      ctx.translate(sx, sy);
    }
    px(-4, -4, W + 8, H + 8, colors.paper);
    drawScenery();
    obstacles.forEach(drawObstacle);
    drawAlerts();
    var starAlt = Math.floor(elapsed * 8) % 2 === 0;
    items.forEach(function (it) {
      if (it.kind === 'shield') sprite(SHIELD_SPRITE, it.x, it.y);
      else sprite(starAlt ? STAR_SPRITE : STAR_SPRITE_ALT, it.x, it.y);
    });
    drawDino();
    particles.forEach(function (pt) { px(pt.x, pt.y, 1, 1, pt.color); });
    popups.forEach(function (pop) {
      ctx.save();
      ctx.globalAlpha = Math.min(1, pop.life / (pop.maxLife * 0.45));
      drawPixelText(pop.text, pop.x + 1, pop.y + 1, colors.paper);
      drawPixelText(pop.text, pop.x, pop.y, pop.accent ? colors.accent : colors.ink);
      ctx.restore();
    });
    drawComboBar();
    ctx.restore();
  }

  function loop(now) {
    raf = 0;
    if (state !== 'running') { draw(); return; }
    var dt = Math.max(0, Math.min((now - last) / 1000, 1 / 30));
    last = now;
    update(dt);
    updateHud();
    draw();
    if (state === 'running') raf = requestAnimationFrame(loop);
  }

  function isJumpKey(e) {
    return e.code === 'Space' || e.key === 'ArrowUp' || e.key === ' ' || e.key === 'w' || e.key === 'W';
  }
  function isDuckKey(e) {
    return e.key === 'ArrowDown' || e.key === 's' || e.key === 'S';
  }
  function isShieldKey(e) {
    return e.key === 'x' || e.key === 'X' || e.key === 'ArrowRight' || e.key === 'Shift';
  }

  function stageInView() {
    var r = stage.getBoundingClientRect();
    return r.bottom > 0 && r.top < window.innerHeight;
  }

  document.addEventListener('keydown', function (e) {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    var t = e.target;
    if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT|BUTTON|A)$/.test(t.tagName))) return;
    if (!stageInView()) return;
    idleSince = performance.now();
    if (isJumpKey(e)) {
      e.preventDefault();
      if (!e.repeat && (state === 'running' || e.code === 'Space' || e.key === ' ')) pressJump();
    } else if (isDuckKey(e)) {
      e.preventDefault();
      if (state === 'running') pressDuck();
    } else if (isShieldKey(e) && state === 'running') {
      e.preventDefault();
      if (!e.repeat) activateShield();
    }
  });
  document.addEventListener('keyup', function (e) {
    if (isJumpKey(e)) releaseJump();
    else if (isDuckKey(e)) releaseDuck();
  });

  // Pointer & touch gestures on stage: tap/hold = jump, swipe down = fast-fall / duck!
  stage.addEventListener('pointerdown', function (e) {
    if (e.button !== 0) return;
    e.preventDefault();
    stage.focus({ preventScroll: true });
    idleSince = performance.now();
    touchStartY = e.clientY;
    touchSwipedDown = false;
    pressJump();
  });
  stage.addEventListener('pointermove', function (e) {
    if (touchStartY === null || touchSwipedDown) return;
    if (e.clientY - touchStartY > 24 && state === 'running') {
      touchSwipedDown = true;
      releaseJump();
      pressDuck();
    }
  });
  ['pointerup', 'pointercancel', 'pointerleave'].forEach(function (type) {
    stage.addEventListener(type, function () {
      touchStartY = null;
      if (touchSwipedDown) {
        touchSwipedDown = false;
        releaseDuck();
      }
      releaseJump();
    });
  });

  // Dedicated mobile touch bar buttons
  if (touchDuckBtn) {
    touchDuckBtn.addEventListener('pointerdown', function (e) {
      e.preventDefault();
      touchDuckBtn.classList.add('is-pressed');
      if (state !== 'running') start();
      pressDuck();
    });
    ['pointerup', 'pointercancel', 'pointerleave'].forEach(function (type) {
      touchDuckBtn.addEventListener(type, function () {
        touchDuckBtn.classList.remove('is-pressed');
        releaseDuck();
      });
    });
  }
  if (touchJumpBtn) {
    touchJumpBtn.addEventListener('pointerdown', function (e) {
      e.preventDefault();
      touchJumpBtn.classList.add('is-pressed');
      pressJump();
    });
    ['pointerup', 'pointercancel', 'pointerleave'].forEach(function (type) {
      touchJumpBtn.addEventListener(type, function () {
        touchJumpBtn.classList.remove('is-pressed');
        releaseJump();
      });
    });
  }

  // Prevent HUD buttons from keeping focus so Space always jumps cleanly.
  [shieldBtn, modeBtn, muteBtn].forEach(function (btn) {
    if (!btn) return;
    btn.addEventListener('pointerdown', function (e) { e.preventDefault(); });
  });
  shieldBtn.addEventListener('click', function () {
    activateShield();
    stage.focus({ preventScroll: true });
  });
  if (modeBtn) {
    modeBtn.addEventListener('click', function () {
      toggleMode();
      stage.focus({ preventScroll: true });
    });
  }
  if (muteBtn) {
    muteBtn.addEventListener('click', function () {
      toggleMute();
      stage.focus({ preventScroll: true });
    });
  }
  skinBtn.addEventListener('pointerdown', function (e) { e.stopPropagation(); e.preventDefault(); });
  skinBtn.addEventListener('click', function () {
    rollSkin();
    stage.focus({ preventScroll: true });
  });

  document.addEventListener('visibilitychange', function () { if (document.hidden) pause(); });
  window.addEventListener('blur', pause);

  night = isNight();
  reset();
  updateHud();
  setMessage(readyText());
  resize();
  readColors();
  setInterval(function () { if (state === 'ready' && !document.hidden) draw(); }, 250);
  if ('ResizeObserver' in window) new ResizeObserver(resize).observe(stage);
  else window.addEventListener('resize', resize);
  new MutationObserver(readColors).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
})();
