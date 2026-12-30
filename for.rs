use std::{thread::sleep, time::Duration};

const P: usize = 23;
const D: usize = 32;
const I: usize = 2 * D;
const H: usize = 128;
const W: usize = 60;
const R: usize = 18;

const W1: usize = P * D;
const B1: usize = W1 + I * H;
const W2: usize = B1 + H;
const B2: usize = W2 + H * P;
const LEN: usize = B2 + P;

fn rand(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 40) as f32 / (1u64 << 24) as f32
}

fn backprop(p: &[f32], g: &mut [f32]) -> f32 {
    g.fill(0.0);
    let n = (P * P) as f32;
    let mut loss = 0.0;
    for a in 0..P {
        for b in 0..P {
            let mut x = [0.0; I];
            for j in 0..D {
                x[j] = p[a * D + j];
                x[D + j] = p[b * D + j];
            }

            let mut z = [0.0; H];
            for h in 0..H {
                z[h] = p[B1 + h];
            }
            for i in 0..I {
                for h in 0..H {
                    z[h] += x[i] * p[W1 + i * H + h];
                }
            }
            let mut a1 = [0.0; H];
            for h in 0..H {
                a1[h] = z[h] / (1.0 + (-z[h]).exp()); // SiLU
            }

            let mut o = [0.0; P];
            for k in 0..P {
                o[k] = p[B2 + k];
            }
            for h in 0..H {
                for k in 0..P {
                    o[k] += a1[h] * p[W2 + h * P + k];
                }
            }
            let mut max = f32::MIN;
            for k in 0..P {
                max = max.max(o[k]);
            }
            let mut e = [0.0; P];
            let mut sum = 0.0;
            for k in 0..P {
                e[k] = (o[k] - max).exp();
                sum += e[k];
            }
            let t = (a + b) % P;
            loss -= (e[t] / sum).ln() / n;

            let mut d = [0.0; P];
            for k in 0..P {
                d[k] = e[k] / sum / n;
            }
            d[t] -= 1.0 / n;
            for k in 0..P {
                g[B2 + k] += d[k];
            }
            let mut dz = [0.0; H];
            for h in 0..H {
                let mut da = 0.0;
                for k in 0..P {
                    g[W2 + h * P + k] += a1[h] * d[k];
                    da += p[W2 + h * P + k] * d[k];
                }
                let s = 1.0 / (1.0 + (-z[h]).exp());
                dz[h] = da * (s + z[h] * s * (1.0 - s));
                g[B1 + h] += dz[h];
            }
            for i in 0..I {
                let mut dx = 0.0;
                for h in 0..H {
                    g[W1 + i * H + h] += x[i] * dz[h];
                    dx += p[W1 + i * H + h] * dz[h];
                }
                let tok = if i < D { a } else { b };
                g[tok * D + i % D] += dx;
            }
        }
    }
    loss
}

fn fall(s: &mut [[char; W]; R], rng: &mut u64) {
    for r in (0..R - 1).rev() {
        for c in 0..W {
            if s[r][c] != '.' {
                continue;
            }
            let side = if rand(rng) < 0.5 { 1 } else { -1 };
            for dx in [0, side, -side] {
                let n = c as isize + dx;
                if n >= 0 && n < W as isize && s[r + 1][n as usize] == ' ' {
                    s[r][c] = ' ';
                    s[r + 1][n as usize] = '.';
                    break;
                }
            }
        }
    }
}

fn draw(s: &[[char; W]; R]) {
    print!("\x1b[H");
    for row in s {
        println!("{}", row.iter().collect::<String>());
    }
}

fn main() {
    for i in (1..=10).rev() {
        println!("T-{i}");
        sleep(Duration::from_secs(1));
    }
    println!("LIFTOFF\x1b[2J");

    let mut rng = 0x5EED_u64;
    let mut p: Vec<f32> = (0..LEN)
        .map(|i| {
            let u = rand(&mut rng) * 2.0 - 1.0;
            let scale = if i < W1 {
                1.7
            } else if i < W2 {
                0.125
            } else {
                0.088
            };
            u * scale
        })
        .collect();
    let (mut g, mut m, mut v) = (vec![0.0; LEN], vec![0.0; LEN], vec![0.0; LEN]);
    let mut s = [[' '; W]; R];

    for step in 0..W * 10 {
        let loss = backprop(&p, &mut g);
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        let clip = (1.0 / (norm + 1e-6)).min(1.0);
        let t = step as i32 + 1;
        for i in 0..LEN {
            let gi = g[i] * clip;
            m[i] = 0.9 * m[i] + 0.1 * gi;
            v[i] = 0.999 * v[i] + 0.001 * gi * gi;
            let mh = m[i] / (1.0 - 0.9f32.powi(t));
            let vh = v[i] / (1.0 - 0.999f32.powi(t));
            p[i] -= 3e-3 * (mh / (vh.sqrt() + 1e-8) + 0.01 * p[i]);
        }

        if s[0][step / 10] == ' ' && ((step % 10) as f32) < loss * 4.0 {
            s[0][step / 10] = '.';
        }
        fall(&mut s, &mut rng);
        draw(&s);
        println!("step {step:3} | loss {loss:.4}");
        sleep(Duration::from_millis(20));
    }
    for _ in 0..R {
        fall(&mut s, &mut rng);
        draw(&s);
        sleep(Duration::from_millis(50));
    }
}
