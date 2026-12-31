# Fleet deploy with Ansible

Runs the same steps as the verified manual setup in `../airgap/README.md`,
on many units at once, from one control machine on the site LAN.

Run every command from this folder (`deploy/ansible/`), so `ansible.cfg` applies.

## Control machine (once)

```bash
uv tool install ansible-core           # or: pipx install ansible-core
cp -r inventory/example inventory/local   # git-ignored: real addresses live here
```

Fill in `inventory/local/hosts.yml` (one entry per unit) and
`inventory/local/group_vars/wpu.yml` (package host address, channel).

## Users on a unit

| User | Used for | Root |
|---|---|---|
| `wpu-deploy` | Ansible and staff SSH logins, key only | full, via sudo |
| `dreamvu` | runs the app, owns its files | only the mode-switching `systemctl` calls in `deploy/sudoers/wpu-client` |

Keeping these apart means a bug in the app cannot become root on the unit.

## Add a unit

1. **Enroll its SSH host key.** Ansible refuses unknown keys:
   ```bash
   scripts/enroll-host.sh 192.168.1.60
   ```
   The script asks for the fingerprint shown on the unit's own screen
   (`ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`) and only records the
   key if the two match. After a reimage: `--replace 192.168.1.60`.
2. **Add it to `inventory/local/hosts.yml`.**
3. **Create the deploy login**, connected as the image's first user (key or password):
   ```bash
   ansible-playbook playbooks/access.yml -l wpu-60 -e ansible_user=dreamvu
   ```
4. **Check the deploy login works:**
   ```bash
   ansible wpu-60 -m ping
   ```
5. **Lock it down.** This removes `dreamvu`'s blanket sudo and SSH password logins:
   ```bash
   ansible-playbook playbooks/access.yml -l wpu-60 -e access_lockdown=true
   ```
   It refuses to run unless connected as `wpu-deploy`, so it cannot cut off
   the login it is running under.

Several units cloned from one SD card share a host key. The access playbook
stops if it sees that and says how to fix it on each unit.

## Staff access

Each person or machine gets its own key file, listed in
`deploy_ssh_pubkey_files` (`inventory/local/group_vars/wpu.yml`). Re-run
`playbooks/access.yml` after adding or removing one; the list is applied
exactly, so a removed key stops working on every unit.

## Manual setup after lockdown

`dreamvu` can no longer run `scripts/setup.sh` itself. Log in as `wpu-deploy`
and run it for the kiosk user:

```bash
cd /home/dreamvu/am-wpu && sudo WPU_USER=dreamvu ./scripts/setup.sh
```

`scripts/switch-mode.sh` keeps working as `dreamvu`.
