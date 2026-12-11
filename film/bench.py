import bpy, sys, time
sc = bpy.context.scene
eng = sys.argv[sys.argv.index('--') + 1]
sc.render.resolution_percentage = 50
if eng == 'cycles':
    sc.render.engine = 'CYCLES'
    cy = sc.cycles; cy.device = 'CPU'; cy.samples = 24; cy.use_denoising = True
    for a, v in (('volume_step_rate', 4.0), ('volume_max_steps', 256), ('max_bounces', 4), ('volume_bounces', 1), ('transparent_max_bounces', 8)):
        try: setattr(cy, a, v)
        except Exception as e: print('cy', a, e)
sc.render.threads_mode = 'AUTO'
for f in (430, 880):
    t = time.time(); sc.frame_set(f); sc.render.filepath = f'/tmp/out_{eng}_{f}.png'
    bpy.ops.render.render(write_still=True)
    print(f'BENCH {eng} frame {f}: {time.time() - t:.1f}s', flush=True)
