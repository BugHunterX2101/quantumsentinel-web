// Additional terms under AGPL-3.0 section 7: see NOTICE
/**
 * QuantumSentinel — the user's own ML-DSA-65 key, made and kept by this browser.
 *
 * The browser makes the pair itself (Web Crypto) and keeps the private half in
 * IndexedDB as a key object that no script can read out. The server gets the
 * public half (backend/services/signing_keys.py). What is signed is written
 * here from what the user entered, never taken from the server; docs/api.md,
 * "Signing orders", has the rules and tests/test_frontend_signing.py holds
 * this file to the backend's.
 */
const orderSigning = (() => {
  const ALGORITHM = { name: 'ML-DSA-65' };
  const ORDER_SECONDS = 120;  // how long a signed order is good for

  const base64 = (bytes) => btoa(Array.from(new Uint8Array(bytes), (b) => String.fromCharCode(b)).join(''));
  const hex = (bytes) => Array.from(new Uint8Array(bytes), (b) => b.toString(16).padStart(2, '0')).join('');

  /** The shortest decimal that is this number, without an exponent. */
  function decimalText(value) {
    if (value == null) return null;
    const [mantissa, exponent] = Number(value).toExponential().split('e');
    const digits = mantissa.replace('.', '');
    const point = Number(exponent) + 1;  // how many digits come before it
    if (point <= 0) return `0.${'0'.repeat(-point)}${digits}`;
    return point >= digits.length ? digits.padEnd(point, '0') : `${digits.slice(0, point)}.${digits.slice(point)}`;
  }

  const canonicalText = (said) => JSON.stringify(Object.fromEntries(Object.keys(said).sort().map((name) => [name, said[name]])));

  const enrolmentText = (userId, fingerprint, timestamp) =>
    canonicalText({ protocol: 'QS-KEY-ENROLL-V1', user_id: userId, fingerprint, timestamp });

  const orderText = (userId, order, envelope) => canonicalText({
    ...envelope,
    protocol: 'QS-ORDER-V1',
    user_id: userId,
    asset: order.asset.toUpperCase(),
    side: order.side.toUpperCase(),
    quantity: decimalText(order.quantity),
    order_type: order.order_type.toUpperCase(),
    limit_price: decimalText(order.limit_price),
    stop_price: decimalText(order.stop_price),
    time_in_force: order.time_in_force.toUpperCase(),
  });

  /**
   * The mandate for the request `asked`, a canary: its limits as asked for, in
   * the rest of the terms the server offers (`offered`: the scale, the rate it
   * was worked out at and the time).
   */
  const mandateText = (userId, asked, offered) => canonicalText({
    protocol: 'QS-MANDATE-V1',
    user_id: userId,
    deployment_id: asked.id,
    strategy_version_id: asked.strategy_version_id,
    max_buy_value: decimalText(asked.max_buy_value),
    max_orders_per_session: asked.max_orders_per_session,
    price_unit: offered.price_unit,
    scale: offered.scale,
    home_currency: offered.home_currency,
    home_rate: offered.home_rate,
    timestamp: offered.timestamp,
    expires_at: offered.expires_at,
  });

  const sign = async (privateKey, text) =>
    base64(await crypto.subtle.sign(ALGORITHM, privateKey, new TextEncoder().encode(text)));

  // One key a user: { user_id, fingerprint, private_key }.
  function stored(mode, act) {
    return new Promise((resolve, reject) => {
      const opening = indexedDB.open('qs_signing', 1);
      opening.onupgradeneeded = () => opening.result.createObjectStore('keys', { keyPath: 'user_id' });
      opening.onerror = () => reject(opening.error);
      opening.onsuccess = () => {
        const db = opening.result;
        const change = db.transaction('keys', mode);
        const asked = act(change.objectStore('keys'));
        change.oncomplete = () => { db.close(); resolve(asked.result); };
        change.onabort = () => { db.close(); reject(change.error); };
      };
    });
  }

  const makeKey = () => crypto.subtle.generateKey(ALGORITHM, false, ['sign', 'verify']);

  return {
    decimalText, enrolmentText, orderText, mandateText, sign,

    /** Whether this browser can make and keep such a key. */
    async supported() {
      try {
        await makeKey();
        await stored('readonly', (keys) => keys.count());
        return true;
      } catch { return false; }
    },

    find: (userId) => stored('readonly', (keys) => keys.get(userId)),
    forget: (userId) => stored('readwrite', (keys) => keys.delete(userId)),

    /**
     * Make a key, keep it, and return the enrolment request for it. It is kept
     * before it is sent: if the answer is lost, the server's list still names
     * the key by its fingerprint.
     */
    async create(userId, label, password, timestamp) {
      const pair = await makeKey();
      const publicKey = await crypto.subtle.exportKey('raw-public', pair.publicKey);
      const fingerprint = hex(await crypto.subtle.digest('SHA-256', publicKey));
      const signature = await sign(pair.privateKey, enrolmentText(userId, fingerprint, timestamp));
      await stored('readwrite', (keys) => keys.put({ user_id: userId, fingerprint, private_key: pair.privateKey }));
      return { public_key: base64(publicKey), label, timestamp, signature, password };
    },

    /** The request body for `order`, signed with the user's key `keyId`. */
    async signedOrder(userId, keyId, privateKey, order, timestamp) {
      const envelope = {
        order_id: crypto.randomUUID(),
        nonce: hex(crypto.getRandomValues(new Uint8Array(24))),
        timestamp,
        expires_at: timestamp + ORDER_SECONDS,
      };
      return { ...order, ...envelope, key_id: keyId, signature: await sign(privateKey, orderText(userId, order, envelope)) };
    },
  };
})();
