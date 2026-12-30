import { ink } from './design'
import { digits, font, price, qty, type Desk, type Wall } from './flowdata'
import { useCanvas } from './fx'
import { tr } from './lang'

const HEAD = 19, MID = 30
/** Every price step around the market, sellers above and buyers below: what waits there, and what waits up to there. */
export function Ladder({ desk, big }: { desk: Desk; big: Wall[] }) {
  const last = desk.shots.at(-1), { step } = desk
  const cv = useCanvas((g, w, h) => {
    if (!last || !step) return
    const dec = digits(step), room = (h - HEAD - MID) / 2, near = (l: number) => Math.round(l / step), a0 = near(last.asks[0][0]), b0 = near(last.bids[0][0])
    const reach = Math.max(6, Math.min(near(last.asks.at(-1)![0]) - a0, b0 - near(last.bids.at(-1)![0])) + 1), n = Math.min(reach, Math.max(4, Math.floor(room / 16))), rh = room / n
    const read = (list: [number, number][], from: number, way: 1 | -1) => { const m = new Map(list.map(l => [near(l[0]), l[1]])); let c = 0; return Array.from({ length: n }, (_, i) => { const k = from + way * i, q = m.get(k) ?? 0; c += q; return { p: k * step, q, c } }) }
    const asks = read(last.asks, a0, 1), bids = read(last.bids, b0, -1), most = Math.max(...asks.map(x => x.q), ...bids.map(x => x.q), 1e-9), full = Math.max(asks.at(-1)!.c, bids.at(-1)!.c, 1e-9)
    const c1 = 74, c2 = 130, c4 = w - 52, lane = c4 - c2 - 10, wall = new Set(big.filter(x => x.heavy).map(x => near(x.price) * x.side))
    g.textBaseline = 'middle'; g.fillStyle = ink('--band'); g.fillRect(0, 0, w, HEAD); g.font = font(10.5, 500); g.fillStyle = ink('--soft'); g.textAlign = 'right'
    g.fillText(tr('PRIX'), c1 - 6, HEAD / 2 + .5); g.fillText(tr('QUANTITÉ'), c2, HEAD / 2 + .5); g.fillText(tr('CUMUL'), w - 7, HEAD / 2 + .5)
    const row = (y: number, x: { p: number; q: number; c: number }, side: 1 | -1, best: boolean) => {
      const col = ink(side > 0 ? '--up' : '--down'), top = Math.round(y), hh = Math.round(y + rh) - top
      if (best) { g.fillStyle = ink(side > 0 ? '--up-soft' : '--down-soft'); g.fillRect(0, top, w, hh) }
      g.fillStyle = col; g.globalAlpha = .2; g.fillRect(c2 + 8, top, x.c / full * lane, hh); g.globalAlpha = 1; g.fillRect(c2 + 8, top + Math.max(1, hh * .22), x.q / most * lane, Math.max(2, hh * .56))
      const yy = y + rh / 2 + .5, heavy = wall.has(near(x.p) * side); g.font = font(11.5, best ? 600 : 400); g.fillStyle = col; g.fillText(price(x.p, dec), c1 - 6, yy)
      g.font = font(11.5, heavy || best ? 600 : 400); g.fillStyle = ink(heavy ? '--warn' : '--strong'); g.fillText(x.q ? qty(x.q) : '–', c2, yy); g.font = font(11); g.fillStyle = ink('--mid'); g.fillText(qty(x.c), w - 7, yy)
    }
    asks.forEach((x, i) => row(HEAD + room - (i + 1) * rh, x, -1, !i)); bids.forEach((x, i) => row(HEAD + room + MID + i * rh, x, 1, !i))
    const y = HEAD + room, fine = Math.max(dec, Math.min(8, digits(Math.max(1e-8, (last.ask - last.bid) || step)))), bp = (last.ask / last.bid - 1) * 1e4
    g.fillStyle = ink('--band'); g.fillRect(0, y, w, MID); g.fillStyle = ink('--line'); g.fillRect(0, y, w, 1); g.fillRect(0, y + MID - 1, w, 1)
    g.textAlign = 'left'; g.font = font(12.5, 600); g.fillStyle = ink('--up'); g.fillText(price(last.bid, fine), 9, y + MID / 2 + .5); g.textAlign = 'right'; g.fillStyle = ink('--down'); g.fillText(price(last.ask, fine), w - 7, y + MID / 2 + .5)
    g.textAlign = 'center'; g.font = font(11); g.fillStyle = ink('--mid'); g.fillText(`${tr('écart')} ${bp < .1 ? bp.toFixed(3) : bp.toFixed(2)} ${tr('pb')}`, w / 2, y + MID / 2 + .5)
  }, [last, step, big])
  return <div className="arena"><canvas ref={cv} role="img" aria-label="Carnet d'ordres prix par prix" /></div>
}
