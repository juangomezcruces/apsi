# meine Abfahrt: Android and iOS app

Live departures for Berlin and Brandenburg public transport, as a native app for Android and iOS built with
[Capacitor](https://capacitorjs.com). The whole UI is one web file (`www/index.html`). Capacitor runs it inside a
native app shell and gives it native GPS, keep-awake, storage and back-button support. The app is in German and
English: it follows the phone's language, and users can change it in the settings.

App ID (bundle ID on iOS, application ID on Android): `com.juangomezcruces.meineabfahrt`. It can never change once
the app is in a store.

## What is in here

| Path | What it is |
|---|---|
| `www/index.html` | The app (HTML, CSS and JS in one file). Edit this. |
| `proxy/` | Small server (Cloudflare Worker) that holds the VBB access key. See [VBB proxy](#vbb-proxy). |
| `docs/privacy-policy.md` | Draft privacy policy (German and English) for juangomezcruces.com. |
| `capacitor.config.json` | App name, ID, background colour, status-bar handling. |
| `android/`, `ios/` | Native projects (Android Studio / Xcode). Generated, then edited for permissions and languages. |
| `assets/logo.png` | Source for all icons and splash screens (placeholder design). |
| `scripts/vendor.mjs` | Copies the Inter font and Capacitor's runtime into `www/` (runs after `npm install`). |

## Data sources

| What | Source | Terms |
|---|---|---|
| Departures, stops, disruptions | **VBB's official API**, through `proxy/` | Production access by application to VBB. VBB must be credited as the source (done in the app's settings and the privacy policy). |
| Fallback when the proxy is down or not set up | transport.rest community servers | Free and best effort, with a rate limit of about 100 requests per minute per IP address. |
| Weather | [Bright Sky](https://brightsky.dev): German Weather Service (DWD) open data | Free for any use, including commercial, with credit to the DWD (done in the settings). Replaces Open-Meteo, whose free tier is non-commercial only. |

The app tries VBB first and switches to transport.rest automatically if VBB fails, showing "Ersatz-Server" / "backup
server" next to the update time. It tries VBB again after 5 minutes. Both use the same 9-digit stop IDs
(e.g. `900100003`), so favourites work with either.

## VBB proxy

VBB's terms do not allow its access key (`accessId`) inside an app, because anyone can extract it. So the app calls
your own small server, which adds the key. The server also caches answers, so 1,000 people looking at Alexanderplatz
cost one VBB request every 30 seconds, not 1,000. It only forwards the three requests the app needs, only from the
app's own web origins, and never passes VBB's error messages on.

### 1. Get VBB access
1. Email api@vbb.de and ask for **demo access** to the HAFAS API. Say it's for the app "meine Abfahrt" and that it
   uses `departureBoard`, `location.name` and `location.nearbystops` through a caching server.
2. When the app works with the demo key, apply for **production access** with the form on
   [unternehmen.vbb.de](https://unternehmen.vbb.de/digitale-services/api/). Mention that the app will be sold and how
   many requests you expect per day and at peak times. VBB agrees rate limits per key.

### 2. Deploy the proxy (free Cloudflare account)

```bash
cd proxy
```

```bash
npx wrangler login
```

```bash
npx wrangler secret put VBB_ACCESS_ID
```

```bash
npm run deploy
```

While you only have a demo key, first uncomment the `VBB_UPSTREAM` line in `proxy/wrangler.toml`, so the proxy talks
to VBB's demo system.

Wrangler prints the proxy's address, e.g. `https://meine-abfahrt-api.<your-account>.workers.dev`. You can also put it
on your own domain (e.g. `api.juangomezcruces.com`) in the Cloudflare dashboard, if the domain's DNS is on Cloudflare.

### 3. Point the app at it
Set `VBB_PROXY_URL` at the top of the script in `www/index.html`, then run `npx cap sync` and build. While it is empty,
the app uses transport.rest only. That's how it ships right now.

To try a proxy without rebuilding, run this in the dev-tools console of the app or browser, then reload:
`localStorage.setItem('dev.vbbProxy', 'https://…workers.dev')`

### Tests and limits
- `npm test` in `proxy/` checks the proxy: key handling, allowed parameters, caching, CORS, error masking.
- Optional per-IP rate limit: add a Cloudflare [rate-limiting binding](https://developers.cloudflare.com/workers/runtime-apis/bindings/rate-limit/)
  named `LIMITER`; `worker.js` uses it when it exists.
- **Not yet tested against the real VBB API**, because that needs a key. The app's VBB code was written from VBB's
  documentation (HAFAS ReST 2.53) and tested with responses in that format. Once you have a demo key, check that
  departures, disruptions and nearby stops look right.

## Requirements
- **Node 24+** (Capacitor 9's CLI refuses older versions).
- **Android**: Android Studio (it brings the SDK and JDK 21).
- **iOS**: a Mac with a current Xcode (16 or newer; the App Store requires the latest SDK). Runs on iOS 16+.
  An Apple Developer account ($99/year) is needed to publish.

## Everyday workflow

```bash
npm install
```

After every change to `www/index.html` or `capacitor.config.json`, copy it into both native projects:

```bash
npx cap sync
```

Run on a connected device or emulator:

```bash
npx cap run android
```

```bash
npx cap run ios
```

Or open the native IDE and press Run:

```bash
npx cap open android
```

```bash
npx cap open ios
```

To quickly try the UI in a desktop browser (use the phone view of the dev tools; add `#demo` to the address for fake
data, useful for store screenshots in either language):

```bash
npm run serve
```

After replacing `assets/logo.png` with a real icon, regenerate all icon and splash sizes:

```bash
npm run assets
```

## Languages
- All text is in the `STR` table near the top of the script in `www/index.html` (`de` and `en`). Add a key to both.
- Setting "Sprache / Language": Automatic (phone language: German if it is German, otherwise English), Deutsch, English.
- Disruption texts come from the data source in the chosen language when it has a translation (VBB often only has German).
- iOS shows the location-permission text in German or English (`ios/App/App/de.lproj` and `en.lproj`). Android's
  permission dialog comes from the system and is already in the phone's language.
- Set up both store listings (description, screenshots) in German and English.

## Publishing

### Google Play
1. Create a [Play Console](https://play.google.com/console) developer account (one-time fee of $25). New *personal*
   accounts must run a closed test with at least 12 testers for 14 days before they can publish to production.
2. Create an upload key, and keep it and its password safe. Never commit it (`*.jks` is git-ignored):
   `keytool -genkey -v -keystore upload.jks -keyalg RSA -keysize 2048 -validity 10000 -alias upload`
3. In Android Studio choose **Build → Generate Signed App Bundle** and upload the `.aab` file.
   Increase `versionCode` in `android/app/build.gradle` for every upload.
4. Fill in the store listing (German and English), content rating, the **Data safety** form (approximate and
   precise location: used for app functionality, not stored, not shared), and the privacy policy URL.

### Apple App Store
1. Join the [Apple Developer Program](https://developer.apple.com/programs/).
2. In Xcode set your Team under *Signing & Capabilities* and bump *Version/Build*, then **Product → Archive** and
   **Distribute App → App Store Connect**. Test it with TestFlight first.
3. In App Store Connect, add both languages, the privacy "nutrition label" (location: app functionality, not linked to
   the user, no tracking), the privacy policy URL, screenshots, and an age rating.
4. Review risk: Apple rejects apps that are "just a website" (guideline 4.2). This app helps its case by working with
   bundled files, native location and keep-awake. The best way to be safe is an iOS feature a website cannot have,
   such as a home-screen or Lock Screen widget for a favourite stop.

### Privacy policy
`docs/privacy-policy.md` is a draft. Fill in the [brackets] and publish it at
**https://juangomezcruces.com/meine-abfahrt/privacy**, the address the app's settings link to (change `PRIVACY_URL`
in `www/index.html` for a different one). Use the same URL in both store consoles. If you sell the app commercially in
Germany, you also need an *Impressum* (legal notice) on your website.

## Charging for it

| Model | How | Notes |
|---|---|---|
| Paid download | Set a price in the store consoles | Simplest, no code changes; fewer people try it. |
| One-time unlock | In-app purchase ("Pro") | Free app with, for example, 2 favourites; Pro unlocks 10 favourites, nearest stops and alerts. |
| Subscription | Auto-renewing in-app purchase | Recurring revenue that matches recurring server costs. |

For in-app purchases on both platforms, add [RevenueCat](https://www.revenuecat.com) (`@revenuecat/purchases-capacitor`).
It handles store receipts, restoring purchases and cross-platform entitlements, and is free up to a revenue threshold.
Digital unlocks **must** use Apple's and Google's billing systems. They keep 15% of revenue in the small-business
programmes (30% otherwise). You will also need the paid-apps agreements, tax forms and a bank account set up in both
consoles. Update the privacy policy when you add purchases.

## Ideas that would make it worth paying for
- Home-screen widgets (iOS WidgetKit / Android Glance) for the next departures at one stop.
- Push alerts for disruptions on your lines (the proxy is the natural place for this).
- Search-as-you-type for adding favourites instead of the free-text list.
