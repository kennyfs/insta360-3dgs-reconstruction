# rclone-3dgs (Google OAuth app)

`rclone-3dgs` is a personal OAuth client used only by the owner of this
repository. It lets [rclone](https://rclone.org) on the owner's own machines
read and write the owner's own Google Drive folders that hold the data for
this project (Insta360 captures and 3D Gaussian Splatting reconstructions).

- It is not a public service, and nobody else is expected to sign in to it.
- It requests Google Drive access only so that rclone can copy files between
  the owner's computers and the owner's Drive.

Privacy policy: [privacy.md](privacy.md)

Contact: open an issue on this repository.
