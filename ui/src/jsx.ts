/** React's JSX functions, with every visible text passed through the translation table and freed of its colons. */
// @ts-expect-error the real file is named so that it is not redirected here again
import * as real from '../node_modules/react/jsx-runtime.js'
import { tr } from './lang'

const TEXTS = ['title', 'placeholder', 'aria-label']
const CODE = new Set(['code', 'pre', 'textarea', 'style'])
const one = (c: unknown) => typeof c === 'string' ? tr(c) : c
const wrap = (make: (...a: any[]) => unknown) => (type: unknown, props: any, key?: string) => {
  if (typeof type === 'string' && props) {
    let p = props
    if (CODE.has(type)) { /* what is typed or quoted stays as it is, only its label is translated */ }
    else if (typeof p.children === 'string') p = { ...p, children: tr(p.children) }
    else if (Array.isArray(p.children) && p.children.some((c: unknown) => typeof c === 'string')) p = { ...p, children: p.children.map(one) }
    for (const k of TEXTS) if (typeof p[k] === 'string') p = { ...p, [k]: tr(p[k]) }
    return make(type, p, key)
  }
  return make(type, props, key)
}
export const Fragment = real.Fragment, jsx = wrap(real.jsx), jsxs = wrap(real.jsxs)
