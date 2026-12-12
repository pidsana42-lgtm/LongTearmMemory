# Gradient direction round 2: `Qwen/Qwen3-1.7B` (base `Qwen/Qwen3-1.7B-Base` read only to score)

forget set: mean NLL gap (it - base) 0.783 nats/token vs random 0.422; chance cos 2.4e-05

| set | cos ALL | cos embed/head | cos early layers | cos late layers | cos norm/other | cos(sign) ALL | cos(sign) late |
|---|---:|---:|---:|---:|---:|---:|---:|
| wiki (clean prose), descent | +0.0003 | +0.0011 | +0.0002 | +0.0005 | +0.0124 | -0.0150 | +0.0010 |
| forget (PPL_it >> PPL_base), descent | +0.0005 | +0.0019 | +0.0004 | +0.0008 | +0.0190 | -0.0192 | +0.0013 |
| random from same pool, descent | +0.0004 | +0.0019 | +0.0003 | +0.0007 | +0.0136 | -0.0198 | +0.0012 |
| smoltalk assistant loss, ASCENT | -0.0004 | -0.0005 | -0.0001 | -0.0009 | -0.2083 | +0.0189 | -0.0014 |
