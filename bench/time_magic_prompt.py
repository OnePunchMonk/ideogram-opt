"""Time the Gemini Flash magic-prompt rewrite (via OpenRouter) on the eight detailed eval prompts.
Reads the key from OPENROUTER_API_KEY. Writes results/magic_prompt_timing.json. Never writes the key."""
import json, os, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ideogram4.magic_prompt import GeminiFlashMagicPromptV1

PROMPTS = [
  "A rainy evening street in a European market town. A three-storey brick building with white sash windows; the ground floor has a green-painted wooden shopfront with a brass letterbox and a hand-painted gold sign reading 'BLUE HARBOUR BOOKS - EST. 1902'.",
  "A flat-lay photograph of a handwritten recipe card on aged cream paper, lined, with blue ink handwriting: 'Grandma's Lemon Drizzle - 175g butter, 175g sugar, 3 eggs'. A brass measuring spoon rests on the card.",
  "Wide landscape at golden hour: a snow-covered alpine valley with a turquoise glacial lake in the foreground, pine forest on both slopes, a wooden footbridge with iron railings crossing a stream.",
  "A vintage travel poster for 'VISIT LISBON' in art-deco typography, cream background, a tram in cobalt blue climbing a steep yellow street.",
  "Studio product photo of a matte black glass perfume bottle with a gold cap, label on the front reading 'NOCTURNE No. 7' in thin serif capitals.",
  "A crowded railway platform at dusk: commuters in dark wool coats with umbrellas, a departure board showing 'PLATFORM 4 - 18:42 - ABERDEEN'.",
  "A chalk menu board in a café: 'ESPRESSO 2.80', 'FLAT WHITE 3.40', 'OAT LATTE 3.90', 'CARDAMOM BUN 2.50', 'SOURDOUGH TOAST 4.20'.",
  "Interior of a mid-century living room in afternoon light: a teak sideboard with brass pulls, a ceramic vase of pale tulips, a cream bouclé armchair.",
]
mp = GeminiFlashMagicPromptV1(api_key=os.environ["OPENROUTER_API_KEY"])
rows, lat = [], []
for rep in range(2):
  for i, p in enumerate(PROMPTS):
    t0 = time.perf_counter()
    out = mp.expand(p, aspect_ratio="1:1")
    dt = time.perf_counter() - t0
    lat.append(dt)
    rows.append(dict(rep=rep, prompt=i, seconds=round(dt, 2), output_chars=len(out)))
    print("ROW", json.dumps(rows[-1]), flush=True)
summary = dict(calls=len(lat), median_s=round(statistics.median(lat), 2),
               min_s=round(min(lat), 2), max_s=round(max(lat), 2), model="GeminiFlashMagicPromptV1 (OpenRouter)")
print("SUMMARY", json.dumps(summary), flush=True)
out_path = os.path.join(os.path.dirname(__file__), "..", "results", "magic_prompt_timing.json")
json.dump(dict(summary=summary, rows=rows), open(out_path, "w"), indent=2)
