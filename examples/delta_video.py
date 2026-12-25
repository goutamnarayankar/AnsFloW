"""Synthetic streaming example: a small square moves on a static scene."""
import numpy as np

import anspectra as ans

processor = ans.DeltaProcessor(ans.edges, tile=32, threshold=8)

for step in range(5):
    frame = np.full((256, 256, 3), 30, dtype=np.uint8)
    x = 20 + step * 10
    frame[100:140, x:x + 40] = [255, 255, 255]
    result = processor.process(frame)
    print(
        f"frame {step}: changed {result.changed_tiles}/{result.total_tiles} tiles, "
        f"saved {result.saved_ratio:.1%}"
    )
