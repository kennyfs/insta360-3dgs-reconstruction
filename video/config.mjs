// config.mjs: config.py for the Node scripts (same environment variables, same defaults).
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
export const VIDEO = dirname(fileURLToPath(import.meta.url)), REPO = dirname(VIDEO);
export const DATA = process.env.VIDEO_DATA ?? join(REPO, "scratch", "video");
export const WORK = process.env.VIDEO_WORK ?? "/sec/toyo_video";
export const SITE = join(WORK, "site"), SCENES = join(SITE, "scenes.json");
export const URL = `http://127.0.0.1:${process.env.VIDEO_HTTP_PORT ?? 8085}`;
