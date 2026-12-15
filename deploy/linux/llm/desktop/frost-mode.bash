# bash completion for frost-mode
_frost_mode() {
    local cur=${COMP_WORDS[COMP_CWORD]}
    if [ "$COMP_CWORD" -eq 1 ]; then
        COMPREPLY=($(compgen -W "status quantum ai run history help" -- "$cur"))
    elif [ "${COMP_WORDS[1]}" = run ] && declare -F _command_offset >/dev/null; then
        _command_offset 2
    else
        COMPREPLY=($(compgen -W "--notify --force" -- "$cur"))
    fi
}
complete -F _frost_mode frost-mode
