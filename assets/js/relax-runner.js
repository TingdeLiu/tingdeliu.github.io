(function () {
  'use strict';
  // Pixel runner on /relax/: 6 characters with unique perks, double-jumps, duck-slides,
  // fast-fall slams, drone stomp chains, one-way platforms, spring pads, Espresso magnet rush,
  // shockwave shields, and alternating Reviewer 2 / Conference Deadline boss raids.
  var stage = document.querySelector('[data-relax-stage]');
  if (!stage) return;
  var canvas = stage.querySelector('[data-relax-canvas]');
  var message = stage.querySelector('[data-relax-message]');
  var scoreEl = document.querySelector('[data-relax-score]');
  var bestEl = document.querySelector('[data-relax-best]');
  var levelEl = document.querySelector('[data-relax-level]');
  var shieldBtn = document.querySelector('[data-relax-shield]');
  var shieldBar = document.querySelector('[data-relax-shield-bar]');
  var rosterBtn = document.querySelector('[data-relax-roster]');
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
  var GLIDE_GRAVITY = 520;    // Hover Egg's gentle glide descent
  var JUMP_SPEED = 315;
  var DOUBLE_JUMP_SPEED = 282;
  var SPRING_SPEED = 382;
  var CUT_SPEED = 180;        // releasing early gives a crisp ~27px hop (clears stacks & low decks!)
  var FAST_FALL_SPEED = 430;  // pressing Down in mid-air slams down fast
  var STOMP_BOUNCE = 268;     // upward bounce when stomping a drone
  var STOMP_HOLD_BOUNCE = 308;
  var BUFFER_MS = 125;        // jump buffer right before landing
  var COYOTE_SEC = 0.09;      // grace jump window after running off a platform
  var SHIELD_SECONDS = 3.0;
  var COFFEE_SECONDS = 4.5;
  var MAX_CHARGES = 3;
  var SHIELD_METER_MAX = 12;
  var SMASH_BONUS = 15;
  var CRUSH_BONUS = 20;
  var STOMP_BONUS = 25;
  var SPRING_BONUS = 10;
  var STAR_BONUS = 5;
  var COFFEE_BONUS = 20;
  var CLOSE_BONUS = 12;
  var DUCK_BONUS = 10;
  var R2_DODGE_BONUS = 40;
  var R2_STOMP_BONUS = 80;
  var R2_ACCEPT_BONUS = 120;
  var DDL_DODGE_BONUS = 50;
  var DDL_STOMP_BONUS = 100;
  var DDL_ORAL_BONUS = 150;
  var COMBO_DURATION = 3.6;
  var CAPY_MULTIPLIER = 1.5;
  var HARD_MULTIPLIER = 1.5;
  var HEART_GRACE = 1.1;

  var BEST_KEY = 'relax-runner-best';
  var BEST_HARD_KEY = 'relax-runner-best-hard';
  var SKIN_KEY = 'relax-runner-skin';
  var UNLOCK_KEY = 'relax-runner-unlocked';
  var MODE_KEY = 'relax-runner-hard';
  var MUTE_KEY = 'relax-runner-muted';
  var ROLL_MS = 700;
  var SLEEP_MS = 30000;
  var SKIN_ORDER = ['dino', 'tank', 'hover', 'dog', 'robot', 'capy'];

  var TEXT = {
    zh: {
      start: '按空格或点击开始 · 每个角色都有专属技能，左上角摇骰子解锁',
      night: '这么晚还在读论文？跑两步散散心 · 按空格开始',
      paused: '已暂停 · 按空格或点击继续',
      oops: '撞到啦 · ',
      again: '按空格或点击再来一次',
      revise: '按空格或点击再改一版',
      nextVenue: '按空格或点击转投下一会',
      best: function (n) { return '新纪录 ' + n + '！'; },
      majorRevision: 'Reviewer 2 要求大修 · ',
      missedDdl: '错过截稿时间 · ',
      r2Incoming: 'Reviewer 2 降临！躲过红笔弹幕后踩头反杀',
      ddlIncoming: 'DDL 闹钟警报！小心弹跳炸弹与激光，踩头交稿',
      rebuttal: 'Rebuttal 成功 +',
      accepted: 'Accepted! +',
      submitted: '压线交稿 Submitted! +',
      oral: '喜提 Oral! +',
      coffeeRush: '浓缩咖啡狂热！全屏吸星 + 连击锁定',
      heart: '爱心护罩挡下了一击',
      shieldReady: '护盾充能完成！按 X 释放冲击波护盾',
      unlocked: function (name, perk) { return '✦ 解锁新角色：' + name + '（' + perk + '）！'; },
      switched: function (name, perk, count) { return name + ' · ' + perk + '（已解锁 ' + count + '/6）'; },
      rosterTitle: function (count) { return '点击切换已解锁角色（' + count + '/6）· 摇骰子或达成成就可解锁全部'; },
      repeat: '（又是它）',
      bang: '！',
      faster: '速度飙升！',
      modeNormal: '标准',
      modeHard: '硬核',
      modeSwitchedHard: '已切换硬核模式：起步更快、弹幕更密、得分 ×1.5',
      modeSwitchedNormal: '已切换标准模式',
      sfxOn: '音 开',
      sfxOff: '静音',
      summary: function (s) {
        var parts = ['最高连击 ×' + s.maxCombo];
        if (s.stomps) parts.push('踩杀 ' + s.stomps);
        if (s.rebuttals) parts.push('战绩 ' + s.rebuttals);
        if (s.stars) parts.push('星星 ' + s.stars);
        return parts.join(' · ');
      },
      tips: [
        '',
        '解锁高台与弹簧板！中空无人机可下蹲或踩头',
        '跳蹲连段 & 浓缩咖啡狂热开启！',
        '注意右侧「!」预警：高速无人机 & 弹跳球',
        'Boss 袭击开启：Reviewer 2 与 DDL 轮番登场！',
        '极速节奏区：善用角色技能保持连击！'
      ],
      skins: {
        dino: ['小恐龙', 'N 普通', '二段跳'],
        tank: ['履带小车', 'N 普通', '速降碎箱'],
        hover: ['悬浮蛋仔', 'N 普通', '磁力滑翔'],
        dog: ['机器狗', 'SR 史诗', '高弹长连击'],
        robot: ['铁皮机器人', 'SSR 传说', '开局盾+喷气跳'],
        capy: ['金色卡皮巴拉', 'UR 金色传说', '爱心盾+二段跳+×1.5']
      }
    },
    en: {
      start: 'Space / tap to run · Every character has a unique perk!',
      night: 'Still reading papers this late? One crisp run, then bed · Press Space',
      paused: 'Paused · Space or tap to resume',
      oops: 'Crashed · ',
      again: 'Space or tap to try again',
      revise: 'Space or tap to revise & resubmit',
      nextVenue: 'Space or tap to target the next venue',
      best: function (n) { return 'New best: ' + n + '! '; },
      majorRevision: 'Reviewer 2 asks for major revisions · ',
      missedDdl: 'Missed the submission deadline · ',
      r2Incoming: 'Reviewer 2 raid! Dodge darts, then stomp to rebut',
      ddlIncoming: 'DDL Alarm! Hop clock-bombs, duck beams, stomp to submit',
      rebuttal: 'Rebuttal accepted +',
      accepted: 'Accepted! +',
      submitted: 'Submitted on time! +',
      oral: 'Spotlight Oral! +',
      coffeeRush: 'Espresso Rush! Star magnet + combo freeze',
      heart: 'Heart shield blocked a hit',
      shieldReady: 'Shield charged! Press X for shockwave shield',
      unlocked: function (name, perk) { return '✦ Unlocked: ' + name + ' (' + perk + ')!'; },
      switched: function (name, perk, count) { return name + ' · ' + perk + ' (' + count + '/6 unlocked)'; },
      rosterTitle: function (count) { return 'Switch unlocked characters (' + count + '/6) · Roll dice or hit milestones for more'; },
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
        if (s.rebuttals) parts.push('Bosses ' + s.rebuttals);
        if (s.stars) parts.push('Stars ' + s.stars);
        return parts.join(' · ');
      },
      tips: [
        '',
        'Platforms & spring pads! Duck or stomp mid drones',
        'Hop-duck combos & Espresso Rush unlocked',
        'Watch for ! alerts: sniper drones & bouncers',
        'Boss raids: Reviewer 2 & Conference DDL!',
        'High-speed gauntlet: use your perk to hold ×5!'
      ],
      skins: {
        dino: ['Dino', 'N Common', '2x Jump'],
        tank: ['Tread Cart', 'N Common', 'Slam Crush'],
        hover: ['Hover Egg', 'N Common', 'Magnet Glide'],
        dog: ['Robot Dog', 'SR Epic', 'Spring Combo'],
        robot: ['Tin Robot', 'SSR Legendary', 'Shield + Jet'],
        capy: ['Golden Capybara', 'UR Golden Legend', 'Heart + 2x + 1.5x']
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

  function buildCrouch(body, legs, picks) {
    return [0, 1].map(function (idx) {
      var full = body.concat(legs[idx]);
      var compact = picks.map(function (rowIdx, i) {
        var r = full[rowIdx];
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
      weight: 26, frames: FRAMES, dead: DEAD, sleep: SLEEP,
      crouch: buildCrouch(BODY, LEGS, [1, 2, 3, 4, 7, 9, 10, 12, 14, 16]),
      hit: [5, 3, 2], airJumps: 1
    },
    tank: {
      weight: 26, frames: TANK, dead: swap(TANK[0], /[wa]/g, 'g'), sleep: swap(TANK[0], /w/g, 'v'),
      crouch: buildCrouch(TANK_BODY, TANK_LEGS, [1, 2, 3, 4, 8, 9, 10, 14, 15, 16]),
      hit: [5, 2, 2], airJumps: 0, crusher: true
    },
    hover: {
      weight: 26, frames: HOVER, dead: swap(HOVER[0], /[oa]/g, 'g'), sleep: swap(HOVER[0], /o/g, 'v'),
      crouch: buildCrouch(HOVER_BODY, HOVER_LEGS, [1, 2, 4, 5, 6, 8, 9, 10, 14, 15]),
      hit: [8, 3, 1], airJumps: 0, magnet: true, glide: true
    },
    dog: {
      weight: 15, frames: DOG, dead: swap(DOG[0], /[oa]/g, 'g'), sleep: swap(DOG[0], /o/g, 'm'),
      crouch: buildCrouch(DOG_BODY, DOG_LEGS, [3, 4, 5, 6, 8, 9, 10, 11, 14, 16]),
      hit: [5, 1, 3], airJumps: 0, springy: true
    },
    robot: {
      weight: 5, frames: ROBOT_FRAMES, dead: swap(ROBOT_FRAMES[0], /[oa]/g, 'g'), sleep: ROBOT_SLEEP,
      crouch: buildCrouch(ROBOT_BODY, ROBOT_LEGS, [0, 2, 3, 4, 6, 9, 10, 11, 14, 16]),
      hit: [9, 3, 3], airJumps: 1, startShield: 1
    },
    capy: {
      weight: 2, frames: CAPY, dead: swap(CAPY[0], /e/g, 'd'), sleep: swap(CAPY[0], /e/g, 'd'),
      crouch: buildCrouch(CAPY_BODY, CAPY_LEGS, [1, 2, 5, 6, 7, 8, 9, 11, 14, 16]),
      hit: [3, 1, 4], airJumps: 1, magnet: true
    }
  };
  var CROUCH_H = SKINS.dino.crouch[0].length;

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
  var COFFEE_SPRITE = trace([
    'aaaaaa.',
    'awwaaa#',
    'aaaaa.#',
    'aaaaa##',
    '.aaaa..',
    '######.'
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

  // Full 3x5 pixel font (A-Z, 0-9, +, -, !)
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
    '-': ['...', '...', '###', '...', '...'],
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
    'J': ['..#', '..#', '..#', '#.#', '###'],
    'K': ['#.#', '#.#', '##.', '#.#', '#.#'],
    'L': ['#..', '#..', '#..', '#..', '###'],
    'M': ['#.#', '###', '###', '#.#', '#.#'],
    'N': ['###', '#.#', '#.#', '#.#', '#.#'],
    'O': ['###', '#.#', '#.#', '#.#', '###'],
    'P': ['###', '#.#', '###', '#..', '#..'],
    'Q': ['###', '#.#', '#.#', '###', '..#'],
    'R': ['##.', '#.#', '##.', '#.#', '#.#'],
    'S': ['###', '#..', '###', '..#', '###'],
    'T': ['###', '.#.', '.#.', '.#.', '.#.'],
    'U': ['#.#', '#.#', '#.#', '#.#', '###'],
    'V': ['#.#', '#.#', '#.#', '#.#', '.#.'],
    'W': ['#.#', '#.#', '###', '###', '#.#'],
    'X': ['#.#', '#.#', '.#.', '#.#', '#.#'],
    'Y': ['#.#', '#.#', '.#.', '.#.', '.#.'],
    'Z': ['###', '..#', '.#.', '#..', '###']
  };

  // --- Retro Web Audio synthesizer ---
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
    doubleJump: function () {
      tone(380, 760, 0.085, 'triangle', 0.055);
      tone(520, 920, 0.07, 'square', 0.035, 0.03);
    },
    spring: function () {
      tone(220, 680, 0.13, 'triangle', 0.06);
      tone(440, 960, 0.1, 'sine', 0.045, 0.04);
    },
    duck: function () { tone(200, 120, 0.045, 'triangle', 0.045); },
    slam: function () { tone(360, 95, 0.08, 'sawtooth', 0.05); },
    land: function () { noiseBurst(0.04, 0.045); },
    star: function (c) {
      var base = 520 + Math.min(c, 5) * 65;
      tone(base, base * 1.35, 0.065, 'triangle', 0.055);
    },
    coffee: function () {
      tone(440, 660, 0.06, 'triangle', 0.055, 0);
      tone(660, 880, 0.06, 'triangle', 0.055, 0.055);
      tone(880, 1320, 0.12, 'triangle', 0.06, 0.11);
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
    shieldOn: function () {
      noiseBurst(0.05, 0.055);
      tone(220, 920, 0.16, 'triangle', 0.065);
    },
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
    ddlIn: function () {
      for (var b = 0; b < 4; b++) tone(b % 2 ? 880 : 988, b % 2 ? 880 : 988, 0.045, 'square', 0.045, b * 0.055);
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
  var dino = {
    y: 0, prevY: 0, vy: 0,
    grounded: true, ducking: false, fastFall: false, canCutJump: false,
    airJumps: 1, coyote: 0, slamGrace: 0, onPlatform: null
  };
  var obstacles = [];
  var platforms = [];       // walkable one-way elevated platforms
  var springs = [];         // ground bounce launch pads
  var alerts = [];          // right-edge ! telegraphs for sniper drones
  var items = [];           // stars, coffee mugs & floating shields
  var particles = [];
  var shockwaves = [];      // expanding shield activation shockwaves
  var popups = [];          // floating canvas pixel text popups
  var ghosts = [];          // speed / fast-fall afterimages
  var clouds = [];
  var windLines = [];
  var shootingStar = null;
  var boss = null;          // active Reviewer 2 or Conference DDL boss encounter
  var bossCount = 0;
  var nextBossScore = 460;

  var speed = 0;
  var distance = 0;
  var points = 0;
  var bonus = 0;
  var elapsed = 0;
  var nextGap = 0;
  var charges = 0;
  var shieldMeter = 0;
  var shieldLeft = 0;
  var coffeeLeft = 0;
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
  var unlocked = ['dino'];
  var rolling = false;
  var idleSince = performance.now();
  var night = false;
  var stars = [];
  var touchStartY = null;
  var touchSwipedDown = false;

  try { bestNormal = parseInt(localStorage.getItem(BEST_KEY), 10) || 0; } catch (e) { bestNormal = 0; }
  try { bestHard = parseInt(localStorage.getItem(BEST_HARD_KEY), 10) || 0; } catch (e) { bestHard = 0; }
  try { var savedSkin = localStorage.getItem(SKIN_KEY); if (SKINS[savedSkin]) skin = savedSkin; } catch (e) { /* keep dino */ }
  try {
    var savedUnlocked = JSON.parse(localStorage.getItem(UNLOCK_KEY) || '[]');
    if (Array.isArray(savedUnlocked)) {
      savedUnlocked.forEach(function (s) { if (SKINS[s] && unlocked.indexOf(s) === -1) unlocked.push(s); });
    }
  } catch (e) { /* default unlocked */ }
  if (unlocked.indexOf(skin) === -1) unlocked.push(skin);
  try { hardMode = localStorage.getItem(MODE_KEY) === '1'; } catch (e) { hardMode = false; }

  function saveUnlocked() {
    try { localStorage.setItem(UNLOCK_KEY, JSON.stringify(unlocked)); } catch (e) { /* ignore */ }
  }

  function unlockSkin(id, silent) {
    if (!SKINS[id] || unlocked.indexOf(id) !== -1) return false;
    unlocked.push(id);
    saveUnlocked();
    if (!silent) {
      var info = T.skins[id];
      sfx.shieldGet();
      addPopup('NEW SKIN!', DINO_X + 4, GROUND - 38, true);
      toast(T.unlocked(info[0], info[2]));
      updateHud();
    }
    return true;
  }

  function maxAirJumps() { return SKINS[skin].airJumps || 0; }
  function comboDuration() { return SKINS[skin].springy ? COMBO_DURATION * 1.45 : COMBO_DURATION; }
  function hasMagnet() { return coffeeLeft > 0 || !!SKINS[skin].magnet; }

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
  function toast(text) { setMessage(text); tipUntil = elapsed + 2.2; }
  function pad(n) { return ('00000' + Math.floor(n)).slice(-5); }
  function score() { return Math.floor(points) + Math.floor(bonus); }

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
      life: 0.74,
      maxLife: 0.74,
      accent: !!accent
    });
  }

  function spawnDust(x, y, count, spreadY) {
    for (var i = 0; i < count; i++) {
      particles.push({
        x: x + Math.random() * 8 - 4,
        y: y - Math.random() * (spreadY || 3),
        vx: -25 + Math.random() * 65,
        vy: -15 - Math.random() * 55,
        life: 0.25 + Math.random() * 0.22,
        color: i % 2 ? colors.muted : colors.ink
      });
    }
  }

  function addCombo(meterAdd) {
    comboHits++;
    comboTimer = comboDuration();
    var nextCombo = comboHits >= 14 ? 5 : comboHits >= 9 ? 4 : comboHits >= 5 ? 3 : comboHits >= 2 ? 2 : 1;
    if (nextCombo > combo) {
      combo = nextCombo;
      if (combo > runStats.maxCombo) runStats.maxCombo = combo;
      if (combo === 5) unlockSkin('dog');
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
    var mult = combo * (hardMode ? HARD_MULTIPLIER : 1) * (coffeeLeft > 0 ? 1.5 : 1);
    var gained = Math.round(base * mult);
    bonus += gained;
    if (label) addPopup(label + ' +' + gained, x, y, accent);
    else addPopup('+' + gained, x, y, accent);
    return gained;
  }

  function reset() {
    dino.y = 0; dino.prevY = 0; dino.vy = 0;
    dino.grounded = true; dino.ducking = false; dino.fastFall = false;
    dino.airJumps = maxAirJumps(); dino.coyote = 0; dino.slamGrace = 0; dino.onPlatform = null;
    obstacles = [];
    platforms = [];
    springs = [];
    alerts = [];
    items = [];
    particles = [];
    shockwaves = [];
    popups = [];
    ghosts = [];
    windLines = [];
    shootingStar = null;
    boss = null;
    bossCount = 0;
    nextBossScore = hardMode ? 320 : 460;
    speed = hardMode ? 192 : 142;
    distance = 0;
    points = 0;
    bonus = 0;
    hearts = skin === 'capy' ? 1 : 0;
    invulnerable = 0;
    elapsed = 0;
    nextGap = W * 0.42;
    charges = SKINS[skin].startShield || 0;
    shieldMeter = 0;
    shieldLeft = 0;
    coffeeLeft = 0;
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
    var byR2 = o && (o.type === 'r2' || (o.type === 'dart' && o.bossKind !== 'ddl'));
    var byDdl = o && (o.type === 'ddl' || o.bossKind === 'ddl');
    var lead = byDdl ? T.missedDdl : byR2 ? T.majorRevision : '';
    var again = byDdl ? T.nextVenue : byR2 ? T.revise : T.again;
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
    // Gentle gacha pity: if player has < 4 skins, 30% chance to pick an unowned N/SR skin.
    var unownedCommon = SKIN_ORDER.filter(function (k) {
      return unlocked.indexOf(k) === -1 && SKINS[k].weight >= 10;
    });
    if (unownedCommon.length && Math.random() < 0.30) {
      return unownedCommon[Math.floor(Math.random() * unownedCommon.length)];
    }
    var ticket = Math.random() * 100;
    for (var i = 0; i < SKIN_ORDER.length; i++) {
      var name = SKIN_ORDER[i];
      ticket -= SKINS[name].weight;
      if (ticket < 0) return name;
    }
    return SKIN_ORDER[0];
  }

  function applySkinChoice(next) {
    skin = next;
    try { localStorage.setItem(SKIN_KEY, skin); } catch (e) { /* ignore */ }
    if (state === 'ready' || state === 'over') {
      hearts = skin === 'capy' ? 1 : 0;
      charges = SKINS[skin].startShield || 0;
      dino.airJumps = maxAirJumps();
    }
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
      var isNew = unlockSkin(next, true);
      applySkinChoice(next);
      drawDie(1 + Math.floor(Math.random() * 6));
      var look = SKINS[skin];
      var label = T.skins[skin];
      var lucky = look.weight <= 2 ? '✦✦ ' : look.weight <= 5 ? '★ ' : '';
      var suffix = isNew ? ' NEW!' : (same ? T.repeat : look.weight <= 2 ? T.bang + T.bang : lucky ? T.bang : '');
      var text = lucky + label[1] + ' · ' + label[0] + '（' + label[2] + '）' + suffix;
      if (isNew || look.weight <= 5) sfx.shieldGet(); else sfx.star(2);
      showSkinNotice(text);
      updateHud();
    }, ROLL_MS);
  }

  function cycleRoster() {
    ensureAudio();
    var sorted = SKIN_ORDER.filter(function (k) { return unlocked.indexOf(k) !== -1; });
    var idx = sorted.indexOf(skin);
    var next = sorted[(idx + 1) % sorted.length];
    applySkinChoice(next);
    sfx.star(sorted.indexOf(next) + 1);
    var info = T.skins[skin];
    showSkinNotice(T.switched(info[0], info[2], sorted.length));
    updateHud();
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
    } else {
      reset();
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
    if (dino.grounded || dino.coyote > 0) {
      jump(false);
    } else if (dino.airJumps > 0) {
      jump(true);
    } else {
      bufferedAt = performance.now();
    }
  }

  function releaseJump() {
    holding = false;
    if (state === 'running' && dino.canCutJump && dino.vy < -CUT_SPEED) dino.vy = -CUT_SPEED;
  }

  function jump(isDouble) {
    dino.ducking = false;
    dino.fastFall = false;
    dino.onPlatform = null;
    dino.coyote = 0;
    dino.grounded = false;
    bufferedAt = -1;
    if (isDouble) {
      dino.canCutJump = false;
      dino.airJumps--;
      dino.vy = -DOUBLE_JUMP_SPEED;
      sfx.doubleJump();
      var feetY = GROUND + dino.y;
      // Crisp horizontal air-ring particles under feet
      for (var i = -3; i <= 3; i++) {
        particles.push({
          x: DINO_X + 10 + i * 2.5, y: feetY,
          vx: i * 28, vy: 12, life: 0.22,
          color: skin === 'robot' || skin === 'capy' ? GOLD.y : colors.accent
        });
      }
    } else {
      dino.canCutJump = true;
      dino.airJumps = maxAirJumps();
      dino.vy = -JUMP_SPEED;
      stompChain = 0;
      sfx.jump();
      spawnDust(DINO_X + 10, GROUND + dino.y, 5, 2);
    }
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
      spawnDust(DINO_X + 8, GROUND + dino.y, 3, 2);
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
    shake(2.0, 0.14);
    var cx = DINO_X + DINO_W / 2;
    var cy = GROUND - DINO_H / 2 + dino.y;
    shockwaves.push({ x: cx, y: cy, r: 6, maxR: 64, life: 0.24, maxLife: 0.24 });
    // Instant shockwave parry: shatter any nearby threat within 58px!
    for (var i = obstacles.length - 1; i >= 0; i--) {
      var o = obstacles[i];
      var ox = o.x + o.w / 2;
      var oy = o.y + o.h / 2;
      if ((ox - cx) * (ox - cx) + (oy - cy) * (oy - cy) <= 58 * 58) {
        performSmash(obstacles.splice(i, 1)[0]);
      }
    }
    updateHud();
  }

  // --- World Entity Constructors ---
  function groundObs(type, x) {
    var size = { crate: [10, 10], crates: [20, 10], cone: [8, 14], stack: [10, 20] }[type];
    return { type: type, crushable: true, x: x, w: size[0], h: size[1], y: GROUND - size[1], vx: 0 };
  }

  function droneObs(lane, x, t) {
    var y = lane === 'high' ? GROUND - 31 : lane === 'mid' ? GROUND - 18 : GROUND - 11;
    var h = lane === 'mid' ? 8 : 7;
    var bob = (t >= 3 && lane !== 'mid') ? (lane === 'high' ? 2.5 : Math.min(5, 2.5 + (t - 3) * 0.4)) : 0;
    return {
      type: 'drone', lane: lane, high: lane === 'high', stompable: true,
      x: x, w: 14, h: h, y: y, baseY: y, bob: bob, phase: Math.random() * 6, vx: 0
    };
  }

  function bouncerObs(x, t, bossKind) {
    var amp = 16 + Math.min(10, t * 1.5);
    return {
      type: 'bouncer', bossKind: bossKind || '', x: x, w: 9, h: 9, y: GROUND - 9,
      amp: amp, freq: 4.2 + Math.min(1.8, t * 0.2), phase: Math.random() * Math.PI, vx: 20 + Math.min(40, t * 4)
    };
  }

  function addPlatform(x, y, w) {
    var p = { x: x, y: y, w: w, h: 4 };
    platforms.push(p);
    return p;
  }

  function addSpring(x) {
    var sp = { x: x, y: GROUND - 5, w: 12, h: 5, boing: 0 };
    springs.push(sp);
    return sp;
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

  function addCoffeeItem(x, y) {
    items.push({ kind: 'coffee', x: x, y: y, baseY: y, w: COFFEE_SPRITE[0].length, h: COFFEE_SPRITE.length, phase: Math.random() * 6 });
  }

  function addShieldItem(x, y) {
    items.push({ kind: 'shield', x: x, y: y, baseY: y, w: SHIELD_SPRITE[0].length, h: SHIELD_SPRITE.length, phase: Math.random() * 6 });
  }

  function pick(list) { return list[Math.floor(Math.random() * list.length)]; }

  // --- Alternating Boss Encounters: Reviewer 2 & Conference DDL ---
  function startBoss() {
    bossCount++;
    var kind = bossCount % 2 === 1 ? 'r2' : 'ddl';
    boss = {
      kind: kind,
      phase: 'enter',
      x: W + 24,
      y: GROUND - 34,
      w: kind === 'ddl' ? 24 : 22,
      h: kind === 'ddl' ? 12 : 10,
      timer: 0,
      shotsLeft: (hardMode ? 4 : 3) + (kind === 'ddl' ? 1 : 0),
      shotIdx: 0,
      lastLane: Math.random() < 0.5 ? 'low' : 'mid',
      aimY: GROUND - 18
    };
    if (kind === 'ddl') {
      sfx.ddlIn();
      toast(T.ddlIncoming);
      addPopup('DDL ALARM!', W * 0.48, 24, true);
    } else {
      sfx.r2In();
      toast(T.r2Incoming);
      addPopup('R2 RAID!', W * 0.52, 24, true);
    }
  }

  function updateBoss(dt) {
    if (!boss) return;
    var targetX = W - 38;
    if (boss.phase === 'enter') {
      boss.x += (targetX - boss.x) * Math.min(1, dt * 6);
      boss.y = GROUND - 36 + Math.sin(elapsed * 5) * 6;
      if (Math.abs(boss.x - targetX) < 1.5) {
        boss.x = targetX;
        boss.phase = 'hover';
        boss.timer = hardMode ? 0.50 : 0.62;
      }
      return;
    }
    if (boss.phase === 'hover') {
      boss.y = GROUND - 34 + Math.sin(elapsed * 4.5) * 8;
      boss.timer -= dt;
      if (boss.timer <= 0) {
        if (boss.shotsLeft > 0) {
          if (boss.kind === 'ddl' && boss.shotIdx % 2 === 0) {
            // DDL drops a fast bouncing clock-bomb along the ground!
            boss.lastLane = 'bomb';
            boss.aimY = GROUND - 14;
          } else {
            boss.lastLane = boss.lastLane === 'low' ? 'mid' : (Math.random() < 0.65 ? 'low' : 'mid');
            boss.aimY = boss.lastLane === 'mid' ? GROUND - 18 : GROUND - 11;
          }
          boss.phase = 'telegraph';
          boss.timer = hardMode ? 0.29 : 0.35;
          sfx.warn();
        } else {
          boss.phase = 'charge_prep';
          boss.aimY = GROUND - 17;
          boss.timer = 0.42;
          sfx.warn();
        }
      }
      return;
    }
    if (boss.phase === 'telegraph') {
      boss.y += (boss.aimY - boss.y) * Math.min(1, dt * 16);
      boss.timer -= dt;
      if (boss.timer <= 0) {
        if (boss.lastLane === 'bomb') {
          var bomb = bouncerObs(boss.x - 4, tier() + 1, 'ddl');
          bomb.phase = 0; // start bounce cleanly from ground
          bomb.vx = hardMode ? 75 : 55;
          obstacles.push(bomb);
        } else {
          obstacles.push({
            type: 'dart', bossKind: boss.kind, lane: boss.lastLane, stompable: false,
            x: boss.x - 6, y: boss.aimY + 1, w: 12, h: 6,
            vx: hardMode ? 148 : 118
          });
        }
        boss.shotsLeft--;
        boss.shotIdx++;
        boss.phase = 'hover';
        boss.timer = hardMode ? 0.44 : 0.56;
      }
      return;
    }
    if (boss.phase === 'charge_prep') {
      boss.y += (boss.aimY - boss.y) * Math.min(1, dt * 14);
      boss.timer -= dt;
      if (boss.timer <= 0) {
        obstacles.push({
          type: boss.kind, lane: 'mid', stompable: true,
          x: boss.x, y: GROUND - (boss.kind === 'ddl' ? 18 : 17), w: boss.w, h: boss.h,
          vx: hardMode ? 88 : 58
        });
        boss = null;
        nextBossScore = score() + (hardMode ? 460 : 580);
        nextGap = W * 0.62;
      }
    }
  }

  // --- Handcrafted Pattern Spawner ---
  function spawn() {
    if (boss) return;
    if (score() >= nextBossScore && !alerts.length &&
        !obstacles.some(function (o) { return o.type === 'r2' || o.type === 'ddl' || o.type === 'dart'; })) {
      startBoss();
      return;
    }

    var t = tier();
    var x = W + 6;
    var group = [];
    var span = 0;
    var pool = ['ground', 'mid_duck', 'double_ground', 'overpass'];
    if (t >= 1) pool.push('hop_duck', 'duck_hop', 'stomp_pair', 'spring_aerial', 'row');
    if (t >= 2) pool.push('sniper', 'bouncer', 'stomp_ladder', 'ceiling_squeeze', 'twin_deck');
    if (t >= 3) pool.push('gauntlet', 'hop_duck', 'sniper', 'spring_aerial', 'bouncer');
    if (t >= 4) pool.push('double_sniper', 'gauntlet', 'twin_deck', 'stomp_ladder');

    var pattern = pick(pool);
    if (pattern === lastPattern && pool.length > 2) pattern = pick(pool);
    lastPattern = pattern;

    var i, gapStep;
    if (pattern === 'ground') {
      var gType = pick(t >= 1 ? ['crate', 'crates', 'cone', 'stack'] : ['crate', 'crates', 'cone']);
      var g = groundObs(gType, x);
      group.push(g);
      if (Math.random() < 0.75) addStarArc(x + g.w / 2, g.y - 20, 3, 14);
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
      for (i = 0; i < 3; i++) addStar(x - 4 + i * 10, GROUND - 6);
    } else if (pattern === 'overpass') {
      // Two-route choice: jump onto the elevated overpass deck for stars/coffee, or dodge crates below!
      var pw = 54 + Math.floor(Math.random() * 14);
      var py = GROUND - 22;
      addPlatform(x + 12, py, pw);
      group.push(groundObs('crate', x + 22));
      if (t >= 2) group.push(groundObs('cone', x + 12 + pw - 10));
      if (t >= 1 && coffeeLeft <= 0 && Math.random() < 0.28) {
        addCoffeeItem(x + 12 + pw * 0.5 - 3, py - 11);
      } else {
        for (i = 0; i < 4; i++) addStar(x + 18 + i * 12, py - 9);
      }
      span = 12 + pw + 6;
    } else if (pattern === 'twin_deck') {
      // Staggered two-tier sky platforms leading into a high stomp target!
      var p1 = addPlatform(x + 8, GROUND - 21, 44);
      var p2 = addPlatform(x + 62, GROUND - 37, 46);
      group.push(groundObs('crates', x + 20));
      var endDrone = droneObs('high', x + 122, t);
      group.push(endDrone);
      addStar(p1.x + 12, p1.y - 9);
      addStar(p1.x + 26, p1.y - 9);
      addStar(p2.x + 14, p2.y - 9);
      addStar(p2.x + 28, p2.y - 9);
      addStar(endDrone.x + 5, endDrone.y - 13);
      span = 136;
    } else if (pattern === 'spring_aerial') {
      // Spring pad launches player high over a tall stack through a rainbow star arc + aerial drone!
      addSpring(x);
      var wall = groundObs('stack', x + 22);
      group.push(wall);
      addStarArc(x + 38, GROUND - 64, 5, 24);
      if (t >= 2) {
        var airD = droneObs('high', x + 68, t);
        group.push(airD);
      }
      span = 82;
    } else if (pattern === 'hop_duck') {
      var hd1 = groundObs(pick(['crate', 'cone']), x);
      gapStep = Math.round(speed * (hardMode ? 0.42 : 0.48) + 28);
      var hd2 = droneObs('mid', x + hd1.w + gapStep, t);
      group.push(hd1, hd2);
      addStar(x + hd1.w / 2, hd1.y - 18);
      addStar(hd2.x + 4, GROUND - 6);
      addStar(hd2.x + 12, GROUND - 6);
    } else if (pattern === 'duck_hop') {
      var dh1 = droneObs('mid', x, t);
      gapStep = Math.round(speed * (hardMode ? 0.38 : 0.44) + 24);
      var dh2 = groundObs(pick(['crate', 'cone']), x + dh1.w + gapStep);
      group.push(dh1, dh2);
      addStar(x + 4, GROUND - 6);
      addStarArc(dh2.x + dh2.w / 2, dh2.y - 18, 2, 8);
    } else if (pattern === 'stomp_pair') {
      var spStep = Math.round(speed * 0.36 + 22);
      var s1 = droneObs('low', x, t);
      var s2 = droneObs(Math.random() < 0.5 ? 'mid' : 'high', x + spStep, t);
      group.push(s1, s2);
      addStar(s1.x + 5, s1.y - 14);
      addStar(s2.x + 5, s2.y - 14);
    } else if (pattern === 'stomp_ladder') {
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
      scheduleSniper(Math.random() < 0.5 ? 'mid' : 'low');
      nextGap = speed * (hardMode ? 0.62 : 0.72) + 46;
      return;
    } else if (pattern === 'double_sniper') {
      var firstLane = Math.random() < 0.5 ? 'low' : 'mid';
      scheduleSniper(firstLane, hardMode ? 0.36 : 0.44);
      scheduleSniper(firstLane === 'low' ? 'mid' : 'low', hardMode ? 0.88 : 1.02);
      nextGap = speed * (hardMode ? 1.15 : 1.32) + 64;
      return;
    } else if (pattern === 'gauntlet') {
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
    if (group.length) {
      var lastOne = group[group.length - 1];
      span = Math.max(span, lastOne.x + lastOne.w - x);
    }
    var baseGap = speed * Math.max(0.32, 0.58 - 0.032 * t) + 26;
    if (hardMode) baseGap *= 0.85;
    nextGap = span + baseGap * (0.85 + Math.random() * 0.45);

    // Floating power-ups in gap: Shield or Espresso
    var hasSpecial = items.some(function (it) { return it.kind !== 'star'; });
    if (t >= 1 && !hasSpecial) {
      var roll = Math.random();
      var pxItem = x + span + (nextGap - span) * 0.45;
      if (charges < MAX_CHARGES && roll < 0.13) {
        addShieldItem(pxItem, GROUND - 50 - Math.floor(Math.random() * 10));
      } else if (coffeeLeft <= 0 && roll >= 0.13 && roll < 0.23) {
        addCoffeeItem(pxItem, GROUND - 38 - Math.floor(Math.random() * 14));
      }
    }
  }

  // --- Hitbox & Special Collisions ---
  function playerBox() {
    var inset = SKINS[skin].hit;
    var feet = GROUND + dino.y;
    if (dino.grounded && dino.ducking) {
      return {
        l: DINO_X + inset[0] - 1,
        r: DINO_X + DINO_W - inset[1] + 1,
        t: feet - 8,
        b: feet
      };
    }
    var top = feet - DINO_H;
    return {
      l: DINO_X + inset[0],
      r: DINO_X + DINO_W - inset[1],
      t: top + inset[2],
      b: feet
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
    var thresh = dino.fastFall ? 0.88 : 0.70;
    return horiz && prevFeet <= o.y + o.h * thresh && feet >= o.y - 1;
  }

  // Tread Cart signature perk: fast-fall slamming onto (or right beside) crates/cones/stacks crushes them!
  function isTankCrush(o) {
    if (!SKINS[skin].crusher || !o.crushable) return false;
    return ((!dino.grounded && (dino.fastFall || dino.vy > 90)) || dino.slamGrace > 0) && hits(o);
  }

  function touchesBox(box) {
    var b = playerBox();
    return b.l - 3 < box.x + box.w && b.r + 3 > box.x && b.t - 3 < box.y + box.h && b.b + 2 > box.y;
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
    var bounceMult = SKINS[skin].springy ? 1.14 : 1;
    dino.vy = -(holding ? STOMP_HOLD_BOUNCE : STOMP_BOUNCE) * bounceMult;
    dino.canCutJump = false;
    dino.fastFall = false;
    dino.grounded = false;
    dino.onPlatform = null;
    dino.airJumps = maxAirJumps();
    hitstop = 0.032;
    shake(2.2, 0.14);
    var isBoss = o.type === 'r2' || o.type === 'ddl';
    burstObstacle(o, isBoss ? 22 : 12, isBoss);

    if (o.type === 'r2') {
      runStats.rebuttals++;
      unlockSkin('robot');
      addCombo(4);
      var pts = awardBonus(R2_STOMP_BONUS, 'REBUTTAL', o.x, o.y - 10, true);
      sfx.rebuttal();
      toast(T.rebuttal + pts);
    } else if (o.type === 'ddl') {
      runStats.rebuttals++;
      unlockSkin('robot');
      addCombo(4);
      var dPts = awardBonus(DDL_STOMP_BONUS, 'SUBMIT!', o.x, o.y - 10, true);
      sfx.rebuttal();
      toast(T.submitted + dPts);
    } else {
      addCombo(2);
      var dogBoost = SKINS[skin].springy ? 1.5 : 1;
      var chainLabel = stompChain > 1 ? ('STOMP X' + stompChain) : 'STOMP';
      awardBonus(Math.round((STOMP_BONUS + (stompChain - 1) * 10) * dogBoost), chainLabel, o.x, o.y - 10, true);
      sfx.stomp(stompChain);
    }
  }

  function performCrush(o) {
    dino.vy = -195;
    dino.canCutJump = false;
    dino.fastFall = false;
    dino.grounded = false;
    hitstop = 0.028;
    shake(2.4, 0.14);
    burstObstacle(o, 14, false);
    addCombo(2);
    awardBonus(CRUSH_BONUS, 'CRUSH', o.x, o.y - 10, true);
    sfx.smash();
  }

  function performSmash(o) {
    hitstop = 0.025;
    shake(2.0, 0.12);
    var isBoss = o.type === 'r2' || o.type === 'ddl';
    burstObstacle(o, isBoss ? 24 : 12, isBoss);
    if (o.type === 'r2') {
      runStats.rebuttals++;
      unlockSkin('robot');
      addCombo(4);
      var pts = awardBonus(R2_ACCEPT_BONUS, 'ACCEPT!', o.x, o.y - 10, true);
      sfx.rebuttal();
      toast(T.accepted + pts);
    } else if (o.type === 'ddl') {
      runStats.rebuttals++;
      unlockSkin('robot');
      addCombo(4);
      var oPts = awardBonus(DDL_ORAL_BONUS, 'ORAL!', o.x, o.y - 10, true);
      sfx.rebuttal();
      toast(T.oral + oPts);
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
    var distMult = (skin === 'capy' ? CAPY_MULTIPLIER : 1) *
      (hardMode ? HARD_MULTIPLIER : 1) *
      (coffeeLeft > 0 ? 1.25 : 1) *
      (1 + (combo - 1) * 0.12);
    points += (dx / 8) * distMult;

    if (invulnerable > 0) invulnerable = Math.max(0, invulnerable - dt);
    if (shieldLeft > 0) shieldLeft = Math.max(0, shieldLeft - dt);
    if (coffeeLeft > 0) coffeeLeft = Math.max(0, coffeeLeft - dt);
    if (dino.coyote > 0) dino.coyote = Math.max(0, dino.coyote - dt);
    if (dino.slamGrace > 0) dino.slamGrace = Math.max(0, dino.slamGrace - dt);

    if (comboTimer > 0) {
      if (coffeeLeft <= 0) comboTimer -= dt;
      if (comboTimer <= 0) resetCombo();
    }

    // Sparkles, fever aura, afterimages & wind
    if ((skin === 'capy' || coffeeLeft > 0) && Math.random() < dt * 13) {
      particles.push({
        x: DINO_X + 2 + Math.random() * 16, y: GROUND - DINO_H + dino.y + 5 + Math.random() * 11,
        vx: speed * 0.7, vy: -35 - Math.random() * 45, life: 0.42,
        color: Math.random() < 0.5 ? GOLD.h : (coffeeLeft > 0 ? colors.accent : GOLD.y)
      });
    }
    if (dino.grounded && dino.ducking && Math.random() < dt * 18) {
      particles.push({
        x: DINO_X + 4, y: GROUND + dino.y - 1, vx: -20, vy: -10 - Math.random() * 25, life: 0.22, color: colors.muted
      });
    }
    if ((dino.fastFall || shieldLeft > 0 || coffeeLeft > 0 || combo >= 4) && Math.random() < dt * 26) {
      ghosts.push({
        x: DINO_X, y: dino.y, ducking: dino.grounded && dino.ducking,
        life: 0.14, maxLife: 0.14
      });
    }
    if (speed > 210 && Math.random() < dt * ((speed - 190) / 14)) {
      windLines.push({ x: W + 4, y: 12 + Math.random() * (GROUND - 20), len: 6 + Math.floor(Math.random() * 12), life: 0.6 });
    }
    if (night && !shootingStar && Math.random() < dt * 0.18) {
      shootingStar = { x: W * (0.4 + Math.random() * 0.5), y: 6 + Math.random() * 18, vx: -220, vy: 55, life: 0.45 };
    }
    if (shootingStar) {
      shootingStar.x += shootingStar.vx * dt;
      shootingStar.y += shootingStar.vy * dt;
      shootingStar.life -= dt;
      if (shootingStar.life <= 0) shootingStar = null;
    }

    // Move platforms & springs first so platform footing stays accurate
    for (var pl = platforms.length - 1; pl >= 0; pl--) {
      platforms[pl].x -= dx;
      if (platforms[pl].x + platforms[pl].w < -12) platforms.splice(pl, 1);
    }
    for (var spIdx = springs.length - 1; spIdx >= 0; spIdx--) {
      var sp = springs[spIdx];
      sp.x -= dx;
      if (sp.boing > 0) sp.boing = Math.max(0, sp.boing - dt);
      if (sp.boing <= 0 && touchesBox(sp)) {
        sp.boing = 0.28;
        dino.vy = -SPRING_SPEED;
        dino.canCutJump = false;
        dino.grounded = false;
        dino.onPlatform = null;
        dino.ducking = false;
        dino.fastFall = false;
        dino.airJumps = maxAirJumps();
        stompChain = 0;
        sfx.spring();
        spawnDust(sp.x + 6, GROUND, 7, 4);
        addCombo(1);
        awardBonus(SPRING_BONUS, 'SPRING', sp.x, GROUND - 22, true);
      }
      if (sp.x + sp.w < -8) springs.splice(spIdx, 1);
    }

    // Player physics + one-way platform collision
    dino.prevY = dino.y;
    if (dino.grounded && dino.onPlatform) {
      var pf = dino.onPlatform;
      var footL = DINO_X + 5;
      var footR = DINO_X + DINO_W - 4;
      if (platforms.indexOf(pf) === -1 || footR <= pf.x || footL >= pf.x + pf.w) {
        dino.grounded = false;
        dino.onPlatform = null;
        dino.ducking = false;
        dino.coyote = COYOTE_SEC;
      }
    }

    if (!dino.grounded) {
      var g = GRAVITY;
      if (holding && dino.vy < 0) {
        g = HOLD_GRAVITY;
      } else if (holding && dino.vy > 0 && SKINS[skin].glide && !dino.fastFall) {
        g = GLIDE_GRAVITY;
      }
      dino.vy += g * dt;
      if (holding && dino.vy > 115 && SKINS[skin].glide && !dino.fastFall) dino.vy = 115;
      dino.y += dino.vy * dt;

      // Keep top inside visible stage
      var minTopY = -(GROUND - DINO_H - 1);
      if (dino.y < minTopY) {
        dino.y = minTopY;
        if (dino.vy < 0) dino.vy = 0;
      }

      // Check landing on elevated one-way platforms while descending
      var landed = false;
      if (dino.vy >= 0) {
        var prevFeet = GROUND + dino.prevY;
        var curFeet = GROUND + dino.y;
        for (var pi = 0; pi < platforms.length; pi++) {
          var plat = platforms[pi];
          if (DINO_X + 5 < plat.x + plat.w && DINO_X + DINO_W - 4 > plat.x &&
              prevFeet <= plat.y + 3 && curFeet >= plat.y) {
            dino.y = plat.y - GROUND;
            dino.vy = 0;
            dino.grounded = true;
            dino.onPlatform = plat;
            landed = true;
            break;
          }
        }
      }
      if (!landed && dino.y >= 0) {
        dino.y = 0;
        dino.vy = 0;
        dino.grounded = true;
        dino.onPlatform = null;
        landed = true;
      }
      if (landed) {
        var wasFast = dino.fastFall;
        if (wasFast) dino.slamGrace = 0.11;
        dino.fastFall = false;
        dino.airJumps = maxAirJumps();
        stompChain = 0;
        var landY = GROUND + dino.y;
        if (wasFast) {
          shake(1.6, 0.09);
          sfx.land();
          spawnDust(DINO_X + 10, landY, 8, 3);
        } else {
          spawnDust(DINO_X + 10, landY, 3, 2);
        }
        if (bufferedAt > 0 && performance.now() - bufferedAt < BUFFER_MS) {
          jump(false);
        } else if (duckHeld) {
          dino.ducking = true;
        }
      }
    } else {
      dino.ducking = duckHeld;
    }

    // Update alerts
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

    updateBoss(dt);

    // Update obstacles
    for (var i = obstacles.length - 1; i >= 0; i--) {
      var o = obstacles[i];
      o.x -= dx + (o.vx || 0) * dt;
      if (o.bob) o.y = o.baseY + Math.round(Math.sin(elapsed * 4.5 + o.phase) * o.bob);
      if (o.type === 'bouncer') {
        o.y = GROUND - o.h - Math.round(Math.abs(Math.sin(elapsed * o.freq + o.phase)) * o.amp);
      }

      if (!o.checkedPass && o.x + o.w < DINO_X + 8) {
        o.checkedPass = true;
        if (o.type === 'r2') {
          runStats.rebuttals++;
          addCombo(3);
          var rPts = awardBonus(R2_DODGE_BONUS, 'REBUTTAL', DINO_X + 8, GROUND - 34, true);
          sfx.rebuttal();
          toast(T.rebuttal + rPts);
        } else if (o.type === 'ddl') {
          runStats.rebuttals++;
          addCombo(3);
          var ddlPts = awardBonus(DDL_DODGE_BONUS, 'SUBMIT', DINO_X + 8, GROUND - 34, true);
          sfx.rebuttal();
          toast(T.submitted + ddlPts);
        } else if ((o.lane === 'mid' || (o.type === 'dart' && o.lane === 'mid')) && dino.grounded && dino.ducking) {
          addCombo(1);
          awardBonus(DUCK_BONUS, 'DUCK', DINO_X + 10, GROUND + dino.y - 18, false);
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

    // Update items (with Star Magnet support!)
    var magnetOn = hasMagnet();
    var magnetRange = coffeeLeft > 0 ? 115 : 58;
    var targetX = DINO_X + 10;
    var targetY = GROUND - 10 + dino.y;
    for (var k = items.length - 1; k >= 0; k--) {
      var it = items[k];
      it.x -= dx;
      var pulled = false;
      if (magnetOn && it.kind === 'star') {
        var mx = targetX - it.x;
        var my = targetY - it.y;
        var distSq = mx * mx + my * my;
        if (distSq < magnetRange * magnetRange && distSq > 1) {
          var dist = Math.sqrt(distSq);
          var pullSpd = coffeeLeft > 0 ? 310 : 195;
          it.x += (mx / dist) * pullSpd * dt;
          it.y += (my / dist) * pullSpd * dt;
          it.baseY = it.y;
          pulled = true;
        }
      }
      if (!pulled) it.y = it.baseY + Math.round(Math.sin(elapsed * 6 + it.phase) * 2);

      if (touchesBox(it)) {
        items.splice(k, 1);
        if (it.kind === 'shield') {
          charges = Math.min(MAX_CHARGES, charges + 1);
          flash(chargesEl);
          sfx.shieldGet();
          addPopup('SHIELD!', it.x, it.y - 6, true);
        } else if (it.kind === 'coffee') {
          coffeeLeft = COFFEE_SECONDS;
          addCombo(3);
          awardBonus(COFFEE_BONUS, 'RUSH!', it.x, it.y - 8, true);
          sfx.coffee();
          if (!boss) toast(T.coffeeRush);
        } else {
          runStats.stars++;
          if (runStats.stars >= 18) unlockSkin('hover');
          addCombo(1);
          awardBonus(STAR_BONUS, null, it.x, it.y - 6, false);
          sfx.star(combo);
          for (var spP = 0; spP < 4; spP++) {
            particles.push({
              x: it.x + 2, y: it.y + 2,
              vx: (Math.random() - 0.5) * 70, vy: -30 - Math.random() * 50,
              life: 0.28, color: spP % 2 ? colors.accent : colors.ink
            });
          }
        }
      } else if (it.x + it.w < -8) {
        items.splice(k, 1);
      }
    }

    // Update shockwaves, particles, popups, ghosts, wind, clouds
    for (var sw = shockwaves.length - 1; sw >= 0; sw--) {
      var wave = shockwaves[sw];
      wave.life -= dt;
      wave.r = wave.maxR * (1 - wave.life / wave.maxLife);
      if (wave.life <= 0) shockwaves.splice(sw, 1);
    }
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

    // Collision resolution (Shield -> Stomp -> Tank Crush -> Heart -> Crash)
    for (var j = obstacles.length - 1; j >= 0; j--) {
      var obs = obstacles[j];
      var stomped = isStomp(obs);
      if (!stomped && !hits(obs)) continue;

      if (shieldLeft > 0) {
        performSmash(obstacles.splice(j, 1)[0]);
      } else if (stomped) {
        performStomp(obstacles.splice(j, 1)[0]);
      } else if (isTankCrush(obs)) {
        performCrush(obstacles.splice(j, 1)[0]);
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

    // Skill unlocks & milestones
    var s = score();
    if (s >= 260) unlockSkin('tank');
    if (hardMode && s >= 1200) unlockSkin('capy');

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
    if (rosterBtn) {
      var info = T.skins[skin];
      var w = SKINS[skin].weight;
      rosterBtn.textContent = info[0] + ' · ' + info[2];
      rosterBtn.title = T.rosterTitle(unlocked.length);
      rosterBtn.classList.toggle('is-ur', w <= 2);
      rosterBtn.classList.toggle('is-rare', w > 2 && w <= 15);
    }
    if (comboEl) {
      comboEl.hidden = state !== 'running' || combo <= 1;
      comboEl.textContent = '×' + combo;
      comboEl.classList.toggle('is-hot', combo >= 4 || coffeeLeft > 0);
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
    var perks = [];
    if (skin === 'capy') perks.push((state === 'ready' || hearts > 0 ? '♥' : '♡') + ' ×' + CAPY_MULTIPLIER);
    if (state === 'running' && coffeeLeft > 0) perks.push('☕ ' + Math.ceil(coffeeLeft) + 's');
    perkEl.hidden = perks.length === 0;
    perkEl.textContent = perks.join(' · ');

    stage.classList.toggle('is-fever', state === 'running' && (coffeeLeft > 0 || combo >= 5));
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
    ghosts.forEach(function (g) {
      ctx.save();
      ctx.globalAlpha = 0.28 * (g.life / g.maxLife);
      var rows = g.ducking ? look.crouch[0] : look.frames[2];
      var gh = g.ducking ? CROUCH_H : DINO_H;
      sprite(rows, g.x, GROUND - gh + Math.round(g.y), ctx, coffeeLeft > 0 ? GOLD.y : colors.accent);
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
    shockwaves.forEach(function (w) {
      var dots = 24;
      for (var d = 0; d < dots; d++) {
        var ang = (d / dots) * Math.PI * 2;
        px(w.x + Math.cos(ang) * w.r, w.y + Math.sin(ang) * w.r, 1, 1, d % 2 ? colors.accent : GOLD.y);
      }
    });
  }

  function drawPlatformsAndSprings() {
    platforms.forEach(function (p) {
      var x = Math.round(p.x);
      var y = Math.round(p.y);
      // Support struts down to ground
      px(x + 4, y + 4, 1, GROUND - (y + 4), colors.rule);
      px(x + p.w - 5, y + 4, 1, GROUND - (y + 4), colors.rule);
      // Girder deck with high-contrast top rail
      px(x, y, p.w, 1, colors.ink);
      px(x, y + 1, p.w, 2, colors.panel);
      for (var sx = x + 2; sx < x + p.w - 2; sx += 5) px(sx, y + 1, 2, 1, colors.accent);
      px(x, y + 3, p.w, 1, colors.muted);
    });

    springs.forEach(function (sp) {
      var x = Math.round(sp.x);
      var lift = sp.boing > 0 ? Math.round(sp.boing * 14) : 0;
      var topY = GROUND - 5 - lift;
      px(x + 1, GROUND - 1, sp.w - 2, 1, colors.ink);
      // Zig-zag coil
      px(x + 4, topY + 2, 4, GROUND - topY - 3, colors.muted);
      // Bright launch pad cap
      px(x, topY, sp.w, 2, colors.ink);
      px(x + 1, topY, sp.w - 2, 1, GOLD.y);
      px(x + 2, topY + 1, sp.w - 4, 1, colors.accent);
    });
  }

  function drawBossSprite(kind, x, y, w, h, flashing) {
    var turn = Math.floor(elapsed * 24) % 2;
    if (kind === 'ddl') {
      // Twin ringing alarm clock bells on top + DDL display
      var bellOff = turn ? -1 : 1;
      px(x + 2 + bellOff, y, 5, 2, GOLD.y);
      px(x + w - 7 - bellOff, y, 5, 2, GOLD.y);
      px(x + 11, y, 2, 2, colors.ink);
      px(x, y + 2, w, h - 2, colors.ink);
      px(x + 1, y + 3, w - 2, h - 4, flashing ? GOLD.y : colors.accent);
      drawPixelText('DDL', x + 6, y + 4, colors.paper);
      return;
    }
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
    if (o.type === 'r2' || o.type === 'ddl') {
      drawBossSprite(o.type, x, y, o.w, o.h, Math.floor(elapsed * 16) % 2 === 0);
      px(x + o.w + 1, y + 4, 5, 1, colors.accent);
      px(x + o.w + 2, y + 6, 4, 1, colors.muted);
      return;
    }
    if (o.type === 'dart') {
      px(x, y + 2, 2, 2, colors.accent);
      px(x + 2, y + 1, 8, 4, colors.ink);
      px(x + 3, y + 2, 6, 2, o.bossKind === 'ddl' ? GOLD.y : colors.accent);
      px(x + 10, y, 2, 2, colors.muted);
      px(x + 10, y + 4, 2, 2, colors.muted);
      return;
    }
    if (o.type === 'bouncer') {
      var alt = Math.max(0, GROUND - (y + o.h));
      var sw = Math.max(3, 8 - Math.floor(alt / 5));
      px(x + Math.floor((o.w - sw) / 2), GROUND - 1, sw, 1, colors.muted);
      px(x + 2, y, 5, 9, colors.ink);
      px(x, y + 2, 9, 5, colors.ink);
      px(x + 1, y + 1, 7, 7, colors.ink);
      px(x + 2, y + 2, 5, 5, o.bossKind === 'ddl' ? GOLD.y : colors.accent);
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
      for (var lx = ax - 18; lx < ax - 2; lx += 4) px(lx, ay + 4, 2, 1, colors.accent);
    });

    if (boss) {
      var bx = Math.round(boss.x);
      var by = Math.round(boss.y);
      var flashBoss = (boss.phase === 'telegraph' || boss.phase === 'charge_prep') && blink;
      drawBossSprite(boss.kind, bx, by, boss.w, boss.h, flashBoss);
      if (boss.phase === 'telegraph' || boss.phase === 'charge_prep') {
        drawPixelText('!', bx - 6, by + 3, colors.accent);
        for (var tlx = bx - 26; tlx < bx - 8; tlx += 4) px(tlx, by + 5, 2, 1, colors.accent);
      }
    }
  }

  function drawSky() {
    var t = performance.now() / 1000;
    stars.forEach(function (s) {
      if (Math.sin(t * 2 + s.phase) > -0.6) px(s.x, s.y, 1, 1, Math.sin(t * 2 + s.phase) > 0.7 ? colors.ink : colors.muted);
    });
    if (shootingStar) {
      px(shootingStar.x, shootingStar.y, 2, 1, GOLD.h);
      px(shootingStar.x + 3, shootingStar.y - 1, 4, 1, colors.muted);
    }
    var mx = W - 30;
    for (var y = -6; y <= 6; y++) {
      for (var x = -6; x <= 6; x++) {
        if (x * x + y * y <= 36 && (x - 3) * (x - 3) + (y + 2) * (y + 2) > 30) px(mx + x, 14 + y, 1, 1, colors.ink);
      }
    }
  }

  function drawScenery() {
    if (night) drawSky();
    // Distant parallax campus/lab skyline emerging as distance builds
    var skyOff = distance * 0.08;
    var firstBlk = Math.floor(skyOff / 38);
    for (var b = firstBlk; b * 38 - skyOff < W; b++) {
      var bh = ((b * 1103515245 + 12345) >>> 16) % 19;
      if (bh < 6) continue;
      var bx = Math.round(b * 38 - skyOff);
      var bw = 10 + (bh % 7);
      px(bx, GROUND - bh - 12, bw, 1, colors.rule);
      px(bx, GROUND - bh - 12, 1, bh + 12, colors.rule);
      px(bx + bw - 1, GROUND - bh - 12, 1, bh + 12, colors.rule);
    }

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
    if (state !== 'running') return;
    if (coffeeLeft > 0) {
      var cRatio = Math.max(0, Math.min(1, coffeeLeft / COFFEE_SECONDS));
      px(0, H - 2, W, 2, colors.rule);
      px(0, H - 2, Math.round(W * cRatio), 2, GOLD.y);
      return;
    }
    if (combo <= 1 || comboTimer <= 0) return;
    var ratio = Math.max(0, Math.min(1, comboTimer / comboDuration()));
    px(0, H - 2, W, 2, colors.rule);
    px(0, H - 2, Math.round(W * ratio), 2, combo >= 4 ? GOLD.y : colors.accent);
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
    drawPlatformsAndSprings();
    obstacles.forEach(drawObstacle);
    drawAlerts();
    var starAlt = Math.floor(elapsed * 8) % 2 === 0;
    var steamFlip = Math.floor(elapsed * 6) % 2;
    items.forEach(function (it) {
      if (it.kind === 'shield') {
        sprite(SHIELD_SPRITE, it.x, it.y);
      } else if (it.kind === 'coffee') {
        sprite(COFFEE_SPRITE, it.x, it.y);
        // Rising espresso steam wisps
        px(it.x + 2 + steamFlip, it.y - 2, 1, 2, colors.accent);
        px(it.x + 5 - steamFlip, it.y - 3, 1, 2, colors.muted);
      } else {
        sprite(starAlt ? STAR_SPRITE : STAR_SPRITE_ALT, it.x, it.y);
      }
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

  [shieldBtn, rosterBtn, modeBtn, muteBtn].forEach(function (btn) {
    if (!btn) return;
    btn.addEventListener('pointerdown', function (e) { e.preventDefault(); });
  });
  shieldBtn.addEventListener('click', function () {
    activateShield();
    stage.focus({ preventScroll: true });
  });
  if (rosterBtn) {
    rosterBtn.addEventListener('click', function () {
      cycleRoster();
      stage.focus({ preventScroll: true });
    });
  }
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
