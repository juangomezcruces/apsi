# Abfahrt: Android and iOS app

Live departures for Berlin and Brandenburg public transport, packaged as a native app for Android and iOS with
[Capacitor](https://capacitorjs.com). The whole UI is the original single-file web app (`www/index.html`).
Capacitor runs that file inside a native app shell and gives it native GPS, keep-awake, storage and back-button support.

> **Working name.** "Abfahrt" and the ID `app.abfahrt.berlin` are placeholders. Choose the final name and ID
> **before the first store upload**: the bundle/application ID can never be changed afterwards. Do not use "BVG" or
> "VBB" in the name, icon or screenshots; both are trademarks, and the stores reject apps that look official.

## What is in here

| Path | What it is |
|---|---|
| `www/index.html` | The app (HTML, CSS and JS in one file). Edit this. |
| `capacitor.config.json` | App name, ID, background colour, status-bar handling. |
| `android/` | Native Android project (Android Studio / Gradle). Generated, then edited for permissions. |
| `ios/` | Native iOS project (Xcode, Swift Package Manager; no CocoaPods needed). |
| `assets/logo.png` | Source for all icons and splash screens (placeholder design). |
| `scripts/vendor.mjs` | Copies the Inter font and Capacitor's runtime into `www/` (runs after `npm install`). |

### Changes from the original web page
- Native **geolocation** (proper permission dialogs) instead of the browser API.
- Native **keep-awake** instead of the Wake Lock API, with a setting to turn it off.
- Settings stored in native **Preferences**. iOS may clear a WebView's `localStorage` when storage runs low.
- **Inter font bundled** in the app instead of loaded from Google Fonts. It works offline, and German courts have
  ruled that loading Google Fonts without consent breaks the GDPR.
- **No polling while the app is in the background**, which saves battery, data and API quota.
- **Android back button**: closes the settings sheet, then leaves the alerts page, then minimises the app.
- Tap outside the settings sheet to cancel. The settings are in German and include an attribution and "not official" line.
- BVG branding removed; the generated web manifest and icon are gone (the native projects provide them).
- Defaults suit a general audience: central stations as favourites, U-Bahn, S-Bahn, bus and tram on.
- `#demo` still works in a browser (`npm run serve` then open `http://localhost:8080/#demo`). Use it for store screenshots.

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

To quickly try the UI in a desktop browser (use the phone view of the dev tools):

```bash
npm run serve
```

After replacing `assets/logo.png` with a real icon, regenerate all icon and splash sizes:

```bash
npm run assets
```

## Publishing

### Google Play
1. Create a [Play Console](https://play.google.com/console) developer account (one-time fee of $25). New *personal*
   accounts must run a closed test with at least 12 testers for 14 days before they can publish to production.
2. Create an upload key, and keep it and its password safe. Never commit it (`*.jks` is git-ignored):
   `keytool -genkey -v -keystore upload.jks -keyalg RSA -keysize 2048 -validity 10000 -alias upload`
3. In Android Studio choose **Build → Generate Signed App Bundle** and upload the `.aab` file.
   Increase `versionCode` in `android/app/build.gradle` for every upload.
4. Fill in the store listing, content rating, the **Data safety** form (location: used for app functionality and not
   stored or shared) and a **privacy policy URL**.

### Apple App Store
1. Join the [Apple Developer Program](https://developer.apple.com/programs/).
2. In Xcode set your Team under *Signing & Capabilities* and bump *Version/Build*, then **Product → Archive** and
   **Distribute App → App Store Connect**. Test it with TestFlight first.
3. In App Store Connect, add the privacy "nutrition label" (approximate/precise location used for app functionality
   and not linked to the user), the privacy policy URL, screenshots, and an age rating.
4. Review risk: Apple rejects apps that are "just a website" (guideline 4.2). This app helps its case by working with
   bundled files, native location and keep-awake. The best way to be safe is an iOS feature a website cannot have,
   such as a home-screen or Lock Screen widget for a favourite stop.

## Before a public release: blockers

1. **Departure data source.** The app calls `v6.vbb.transport.rest` / `v6.bvg.transport.rest`. These are free,
   volunteer-run community proxies with a rate limit of about 100 requests per minute **per IP address**, and they are
   not meant to carry a commercial app's traffic. In testing, the startup burst already got HTTP 429 (too many requests).
   For a real release, choose one:
   - Run your own [`hafas-rest-api`](https://github.com/public-transport/hafas-rest-api) / `vbb-rest` server with a
     cache in front of it, and change `BASES` at the top of the script; or
   - Use VBB's official data. Their timetable data (GTFS) is open data, and VBB grants access to its live
     API on request. Check the licence terms for commercial use and attribution.
   A backend you run also lets you merge the app's requests (one server call instead of about 25 at startup) and
   makes a paid tier enforceable.
2. **Weather.** The free Open-Meteo API is **non-commercial only**. Once the app costs money, either subscribe to an
   [Open-Meteo API plan](https://open-meteo.com/en/pricing) or remove the weather line.
3. **Name and icon.** Pick a final name and have a designer make the icon (`assets/logo.png` is a placeholder).
4. **Privacy policy and legal notice.** Both stores require a privacy policy URL. A German *Impressum* is also needed
   if you sell the app commercially. The app sends stop IDs and coordinates to the transit API and Open-Meteo.

## Charging for it

There are three realistic models. Most transit apps use the last one:

| Model | How | Notes |
|---|---|---|
| Paid download | Set a price in the store consoles | Simplest, no code changes; fewer people try it. |
| One-time unlock | In-app purchase ("Pro") | Free app with, for example, 2 favourites; Pro unlocks 10 favourites, nearest stops and alerts. |
| Subscription | Auto-renewing in-app purchase | Recurring revenue that matches your recurring API and weather costs. |

For in-app purchases on both platforms, add [RevenueCat](https://www.revenuecat.com) (`@revenuecat/purchases-capacitor`).
It handles store receipts, restoring purchases and cross-platform entitlements, and is free up to a revenue threshold.
Digital unlocks **must** use Apple's and Google's billing systems. They keep 15% of revenue in the small-business
programmes (30% otherwise). You will also need the paid-apps agreements, tax forms and a bank account set up in both consoles.

## Ideas that would make it worth paying for
- Home-screen widgets (iOS WidgetKit / Android Glance) for the next departures at one stop.
- Push alerts for disruptions on your lines (needs the backend above).
- Search-as-you-type for adding favourites instead of the free-text list.
- English UI (the app is German only right now).
