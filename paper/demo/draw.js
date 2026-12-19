'use strict';
// A finite drawing vocabulary. No generated strings are executed or parsed as paths.
const paints = {
  red: '#ff6d56',
  orange: '#ff9b45',
  yellow: '#ffda62',
  green: '#65d5ad',
  blue: '#73bafc',
  purple: '#ad99ed',
  pink: '#ff9db5',
  white: '#fff6d9',
};
function illustrate(canvas, scene) {
  const g = canvas.getContext('2d');
  g.setTransform(canvas.width / 900, 0, 0, canvas.height / 810, 0, 0);
  const cream = '#fff8db',
    ink = '#172e46',
    gold = '#ffcf5e';
  const shape = (path, fill) => {
    g.fillStyle = fill;
    g.fill(new Path2D(path));
  };
  const line = (path, color, width = 4) => {
    g.strokeStyle = color;
    g.lineWidth = width;
    g.lineJoin = 'round';
    g.lineCap = 'round';
    g.stroke(new Path2D(path));
  };
  const oval = (x, y, a, b, c, r = 0) => {
    g.beginPath();
    g.ellipse(x, y, a, b, r, 0, Math.PI * 2);
    g.fillStyle = c;
    g.fill();
  };
  const dot = (x, y, a, c) => oval(x, y, a, a, c);
  const box = (x, y, w, h, r, c) => {
    g.fillStyle = c;
    g.beginPath();
    g.roundRect(x, y, w, h, r);
    g.fill();
  };
  const spark = (x, y, n, c) => {
    g.save();
    g.translate(x, y);
    g.scale(n, n);
    shape('M0 -12 Q1 -1 9 0 Q1 1 0 12 Q-1 1 -9 0 Q-1 -1 0 -12', c);
    g.restore();
  };
  let state = 312093;
  const rand = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  const sky = g.createLinearGradient(150, 0, 660, 810);
  sky.addColorStop(0, '#10253e');
  sky.addColorStop(0.58, '#1e4164');
  sky.addColorStop(1, '#427286');
  box(0, 0, 900, 810, 0, sky);
  for (let i = 0; i < 270; i++) {
    let x = rand() * 900,
      y = rand() * 810;
    if (i % 12 === 0) spark(x, y, 0.33 + rand() * 0.6, '#fdf5d8c9');
    else dot(x, y, rand() * 1.7 + 0.45, rand() > 0.48 ? '#fff8d6a3' : '#b3def594');
  }
  const drawing = {
    moon(c) {
      shape(
        'M27 -81 C-48 -98 -108 -23 -76 47 C-43 112 52 100 82 35 C31 62 -32 28 -24 -28 C-21 -53 -2 -72 27 -81',
        c,
      );
      line('M-59 43 Q-47 61 -24 67', '#fff3c88a', 7);
      spark(40, -37, 1.33, cream);
      spark(71, -8, 0.68, c);
      spark(8, -5, 0.65, cream);
    },
    star(c) {
      g.save();
      g.rotate(0.09);
      shape(
        'M0 -80 Q7 -81 13 -65 L31 -28 L74 -21 Q95 -17 78 -1 L46 29 L51 71 Q54 89 36 79 L0 58 L-37 76 Q-55 86 -51 67 L-44 26 L-76 -3 Q-90 -17 -70 -21 L-27 -29 L-9 -70 Q-5 -80 0 -80',
        c,
      );
      line('M-31 -14 L-18 -17 L-6 -41', '#ffffff9e', 6);
      g.restore();
      spark(91, -53, 0.8, gold);
      spark(-84, 56, 0.65, cream);
    },
    planet(c) {
      g.save();
      g.rotate(-0.39);
      oval(0, 0, 119, 24, '#a9dbd1');
      oval(0, -2, 110, 18, '#183653');
      dot(0, 0, 77, c);
      g.save();
      g.beginPath();
      g.arc(0, 0, 77, 0, Math.PI * 2);
      g.clip();
      line('M-100 -48 Q-21 -17 97 -60', '#ffffff55', 17);
      line('M-89 40 Q3 70 99 30', '#833d7152', 22);
      line('M-90 -28 Q0 6 101 -38', '#fffae6a3', 6);
      g.restore();
      line('M-114 0 C-110 32 110 32 114 0', '#fcebc1', 11);
      g.restore();
      spark(83, -93, 0.71, cream);
      dot(-85, -50, 5, gold);
    },
    rocket(c) {
      g.save();
      g.rotate(0.64);
      line('M-86 120 L-86 177 M80 80 L80 150 M103 65 L103 96', '#e7e8c875', 4);
      shape('M-22 59 Q-38 110 0 179 Q38 110 22 59', '#ff9d4a');
      shape('M-15 66 Q-11 106 0 138 Q18 103 14 66', '#fff0a4');
      shape('M-30 -9 Q-93 15 -76 98 L-32 54 L33 54 L76 98 Q93 15 30 -9', c);
      box(-35, 46, 70, 27, 6, '#72c1ba');
      shape('M-39 53 Q-67 -46 0 -133 Q67 -46 39 53 Z', cream);
      shape('M-18 54 Q-30 -65 0 -133 Q-68 -46 -39 54 Z', '#f1d9ab');
      shape('M-30 -79 Q-18 -110 0 -133 Q18 -110 30 -79 Q0 -65 -30 -79', c);
      dot(0, -21, 30, c);
      dot(0, -21, 22, ink);
      dot(0, -21, 17, '#67b7d3');
      dot(-5, -27, 6, cream);
      box(-41, 38, 82, 11, 5, c);
      g.restore();
    },
    mountain(c) {
      shape('M-148 77 L-63 -41 Q-53 -54 -43 -42 L35 73 Z', '#6799ae');
      shape('M-98 6 L-63 -41 Q-53 -54 -43 -42 L-15 2 L-54 -9 L-66 3 L-79 -1Z', cream);
      shape('M-111 79 L10 -91 Q19 -105 28 -91 L139 79Z', c);
      shape('M18 -97 L7 12 L61 79 L139 79 L28 -91Z', '#182b5f44');
      shape('M-43 -16 L10 -91 Q19 -105 28 -91 L69 -28 L38 -42 L17 -13 L-1 -35Z', cream);
      line('M-135 81 H135', '#86cfc5', 7);
    },
    house(c) {
      shape('M-83 -12 L-6 -82 L84 -12 V81 H-83 Z', '#fcecca');
      box(42, -79, 23, 60, 2, '#f2cc91');
      box(39, -84, 29, 8, 2, c);
      shape('M-110 -11 L-17 -97 Q0 -110 15 -97 L109 -11 L93 0 L-1 -79 L-94 1Z', c);
      box(-23, 13, 44, 68, 20, c);
      box(-23, 44, 44, 37, 0, c);
      dot(10, 53, 3, ink);
      for (const x of [-55, 54]) {
        box(x - 15, 8, 30, 38, 4, ink);
        box(x - 11, 12, 22, 30, 2, gold);
        line('M' + x + ' 9 v36 m-13 -17 h26', ink, 3);
      }
      dot(0, -30, 15, ink);
      dot(0, -30, 11, gold);
      line('M-98 82 H98', '#80ceba', 8);
    },
    tree(c) {
      box(-12, -5, 24, 100, 5, '#edac73');
      for (let i = 0; i < 3; i++) {
        g.save();
        g.translate(0, 55 - i * 48);
        g.scale(1 - i * 0.14, 1 - i * 0.07);
        shape('M-87 0 Q-102 -2 -89 -16 L-6 -86 Q0 -94 6 -86 L89 -16 Q102 -2 87 0 Q0 12 -87 0', c);
        shape('M0 5 L0 -90 L89 -16 Q102 -2 87 0Z', '#16435e3a');
        g.restore();
      }
      for (const [a, b] of [
        [-28, 22],
        [38, 25],
        [-11, -16],
        [22, -51],
        [-29, -63],
      ])
        dot(a, b, 5, gold);
      line('M-67 96 H73', '#a6ded0', 6);
    },
    flower(c) {
      line('M0 -10 V91', '#81dbaf', 10);
      oval(-27, 62, 38, 15, '#66cfa2', 0.58);
      oval(31, 52, 38, 16, '#88e0b2', -0.65);
      g.save();
      g.translate(0, -30);
      for (let i = 0; i < 8; i++) {
        g.rotate(Math.PI / 4);
        oval(0, -43, 23, 43, c);
      }
      dot(0, 0, 29, '#f8ca50');
      dot(-8, -9, 6, cream);
      g.restore();
    },
    cloud(c) {
      box(-99, -19, 204, 75, 39, c);
      dot(-54, -16, 42, c);
      dot(3, -32, 58, c);
      dot(58, -9, 38, c);
      line('M-61 -23 Q-50 -45 -29 -34 M-25 -53 Q-9 -79 17 -66', '#ffffffa8', 7);
      for (const x of [-52, 0, 52]) line('M' + x + ' 80 l-8 14', '#c1e1f5', 7);
    },
    sun(c) {
      for (let i = 0; i < 12; i++) {
        g.rotate(Math.PI / 6);
        line('M0 -82 L0 -101', c, 10);
      }
      dot(0, 0, 65, c);
      line('M-43 -18 Q-37 -38 -14 -44', '#ffffff88', 8);
    },
    fish(c) {
      shape('M-54 0 L-116 -51 Q-95 -3 -116 51 Z', c);
      oval(13, 0, 86, 56, c);
      shape('M-12 -33 Q-45 3 -12 33 Q31 2 -12 -33', '#fff3cd8f');
      dot(63, -11, 12, cream);
      dot(66, -11, 6, ink);
      for (let i = 0; i < 3; i++) dot(101 + 9 * i, -58 - i * 20, 4 + i * 1.6, cream);
    },
    boat(c) {
      shape('M-110 31 H111 L75 75 H-77 Z', c);
      line('M-4 -106 V31', cream, 6);
      shape('M-17 -99 L-17 14 H-95Z', cream);
      shape('M10 -78 L89 14 H10Z', c);
      line('M-116 88 q32 -12 58 0 t58 0 t58 0 t58 0', '#95e3d8', 7);
    },
  };
  const posX = [158, 450, 742],
    posY = [142, 399, 663];
  scene.forEach((v, i) => {
    if (!v) return;
    g.save();
    g.translate(posX[i % 3], posY[Math.floor(i / 3)]);
    if (v.motif === 'rocket' && i === 4) g.scale(1.19, 1.19);
    drawing[v.motif](paints[v.color]);
    g.restore();
  });
  // Stable, lightweight flecks give the dark background a printed texture.
  for (let i = 0; i < 20000; i++) {
    g.fillStyle = i % 2 ? '#fff5d50c' : '#0113260d';
    g.fillRect(rand() * 900, rand() * 810, 1.6, 1.6);
  }
}
