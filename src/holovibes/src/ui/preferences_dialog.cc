// Copyright 2025 Digital Holography Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ui/preferences_dialog.hh"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPalette>
#include <QPushButton>
#include <QScrollArea>
#include <QSettings>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStringList>
#include <QVBoxLayout>
#include <algorithm>
#include <limits>
#include <utility>

#include "pipeline/manager.hh"
#include "ui/settings_browser_widget.hh"
#include "ui/settings_file_service.hh"
#include "ui/theme.hh"
#include "ui/theme_editor_dialog.hh"

namespace holovibes::ui {

namespace {
constexpr auto kKeepCurrentConfigKey        = "preferences/always_keep_current_config";
constexpr auto kAutoProcessedRecordCountKey = "preferences/auto_processed_record_count";
constexpr auto kSaveControlsLayoutKey       = "preferences/save_controls_layout_on_exit";
constexpr auto kFocusSliderMinKey           = "preferences/image_rendering/focus_slider_min";
constexpr auto kFocusSliderMaxKey           = "preferences/image_rendering/focus_slider_max";
constexpr int  kDefaultFocusSliderMin       = 1;
constexpr int  kDefaultFocusSliderMax       = 1000;

std::pair<int, int> focus_slider_range(const QSettings &settings) {
  const int minimum = settings.value(kFocusSliderMinKey, kDefaultFocusSliderMin).toInt();
  const int maximum = settings.value(kFocusSliderMaxKey, kDefaultFocusSliderMax).toInt();
  if (minimum <= 0 || minimum >= maximum)
    return {kDefaultFocusSliderMin, kDefaultFocusSliderMax};
  return {minimum, maximum};
}

void save_graph_preferences(QSettings                                             &settings,
                            const holoflow::core::GraphSpecDumpPreferences        &spec,
                            const holoflow::runtime::GraphCompiledDumpPreferences &compiled) {
  settings.beginGroup("preferences/graph_spec");
  settings.setValue("rankdir", static_cast<int>(spec.rankdir));
  settings.setValue("precision", spec.floating_point_precision);
  settings.setValue("node_name", spec.dump_node_name);
  settings.setValue("node_kind", spec.dump_node_kind);
  settings.setValue("node_settings", spec.dump_node_settings);
  settings.setValue("edge_indices", spec.dump_edge_indices);
  settings.endGroup();

  settings.beginGroup("preferences/graph_compiled");
  settings.setValue("rankdir", static_cast<int>(compiled.rankdir));
  settings.setValue("layout", static_cast<int>(compiled.layout));
  settings.setValue("precision", compiled.floating_point_precision);
  settings.setValue("node_name", compiled.dump_node_name);
  settings.setValue("node_kind", compiled.dump_node_kind);
  settings.setValue("node_settings", compiled.dump_node_settings);
  settings.setValue("node_in_out_tids", compiled.dump_node_in_out_tids);
  settings.setValue("edge_indices", compiled.dump_edge_indices);
  settings.setValue("edge_descriptions", compiled.dump_edge_descriptions);
  settings.setValue("section_info", compiled.dump_section_info);
  settings.setValue("section_stream_addr", compiled.dump_section_stream_addr);
  settings.setValue("resource_info", compiled.dump_resource_info);
  settings.endGroup();
}

QSpinBox *create_spin_box(QWidget *parent, int minimum, int maximum, int value) {
  auto *spin_box = new QSpinBox(parent);
  spin_box->setRange(minimum, maximum);
  spin_box->setValue(value);
  return spin_box;
}

QComboBox *create_combo_box(QWidget *parent, const QStringList &items) {
  auto *combo_box = new QComboBox(parent);
  combo_box->addItems(items);
  return combo_box;
}

// Preferences convention: align labels in the left column and controls in the right column.
// Keep checkboxes separate from their labels so every interactive control shares the same edge.
// For rows with multiple controls, order them label, action button, then selector.
void add_control_row(QFormLayout *form, QWidget *control, const QString &text) {
  auto *row    = new QWidget(form->parentWidget());
  auto *layout = new QHBoxLayout(row);
  layout->setContentsMargins(0, 4, 0, 4);
  auto *details        = new QWidget(row);
  auto *details_layout = new QVBoxLayout(details);
  details_layout->setContentsMargins(0, 0, 0, 0);
  auto *label = new QLabel(text, details);
  label->setBuddy(control);
  details_layout->addWidget(label);
  const QString description =
      control->toolTip().isEmpty() ? QObject::tr("Description to be added.") : control->toolTip();
  auto *explanation = new QLabel(description, details);
  explanation->setWordWrap(true);
  QFont small_font = explanation->font();
  small_font.setPointSize(std::max(7, small_font.pointSize() - 1));
  explanation->setFont(small_font);
  explanation->setForegroundRole(QPalette::PlaceholderText);
  details_layout->addWidget(explanation);
  details->setMinimumWidth(220);
  layout->addWidget(details, 1);
  control->setMinimumWidth(180);
  layout->addWidget(control);
  row->setProperty("searchText", (text + ' ' + description).toLower());
  form->addRow(row);
}

void add_checkbox_row(QFormLayout *form, QCheckBox *checkbox, const QString &text) {
  checkbox->setText(QString());
  add_control_row(form, checkbox, text);
}

} // namespace

void restore_graph_preferences(QSettings &settings, holoflow::core::GraphSpecDumpPreferences &spec,
                               holoflow::runtime::GraphCompiledDumpPreferences &compiled) {
  settings.beginGroup("preferences/graph_spec");
  const int spec_rankdir = settings.value("rankdir", static_cast<int>(spec.rankdir)).toInt();
  if (spec_rankdir >= 0 && spec_rankdir <= 1)
    spec.rankdir = static_cast<holoflow::core::GraphSpecDumpPreferences::Rankdir>(spec_rankdir);
  spec.floating_point_precision =
      std::clamp(settings.value("precision", spec.floating_point_precision).toInt(), 0, 17);
  spec.dump_node_name     = settings.value("node_name", spec.dump_node_name).toBool();
  spec.dump_node_kind     = settings.value("node_kind", spec.dump_node_kind).toBool();
  spec.dump_node_settings = settings.value("node_settings", spec.dump_node_settings).toBool();
  spec.dump_edge_indices  = settings.value("edge_indices", spec.dump_edge_indices).toBool();
  settings.endGroup();

  settings.beginGroup("preferences/graph_compiled");
  const int compiled_rankdir =
      settings.value("rankdir", static_cast<int>(compiled.rankdir)).toInt();
  if (compiled_rankdir >= 0 && compiled_rankdir <= 1)
    compiled.rankdir =
        static_cast<holoflow::runtime::GraphCompiledDumpPreferences::Rankdir>(compiled_rankdir);
  const int layout = settings.value("layout", static_cast<int>(compiled.layout)).toInt();
  if (layout >= 0 && layout <= 3)
    compiled.layout = static_cast<holoflow::runtime::GraphCompiledDumpPreferences::Layout>(layout);
  compiled.floating_point_precision =
      std::clamp(settings.value("precision", compiled.floating_point_precision).toInt(), 0, 17);
  compiled.dump_node_name = settings.value("node_name", compiled.dump_node_name).toBool();
  compiled.dump_node_kind = settings.value("node_kind", compiled.dump_node_kind).toBool();
  compiled.dump_node_settings =
      settings.value("node_settings", compiled.dump_node_settings).toBool();
  compiled.dump_node_in_out_tids =
      settings.value("node_in_out_tids", compiled.dump_node_in_out_tids).toBool();
  compiled.dump_edge_indices = settings.value("edge_indices", compiled.dump_edge_indices).toBool();
  compiled.dump_edge_descriptions =
      settings.value("edge_descriptions", compiled.dump_edge_descriptions).toBool();
  compiled.dump_section_info = settings.value("section_info", compiled.dump_section_info).toBool();
  compiled.dump_section_stream_addr =
      settings.value("section_stream_addr", compiled.dump_section_stream_addr).toBool();
  compiled.dump_resource_info =
      settings.value("resource_info", compiled.dump_resource_info).toBool();
  settings.endGroup();
}

namespace {

class PreferencesDialog : public QDialog {
public:
  using GraphSpecDumpPreferences     = holoflow::core::GraphSpecDumpPreferences;
  using GraphCompiledDumpPreferences = holoflow::runtime::GraphCompiledDumpPreferences;

  PreferencesDialog(QWidget *parent, holovibes::pipeline::Manager &manager,
                    ArrayProcessingOptions       &options,
                    std::function<void(bool)>     on_processing_changed,
                    std::function<void(int, int)> on_focus_slider_range_changed)
      : QDialog(parent), manager_(manager), options_(options),
        on_processing_changed_(std::move(on_processing_changed)),
        on_focus_slider_range_changed_(std::move(on_focus_slider_range_changed)) {
    setWindowTitle(tr("Preferences"));
    setMinimumSize(640, 420);
    resize(900, 620);

    auto *dialog_layout = new QVBoxLayout(this);
    auto *browser       = new SettingsBrowserWidget(tr("Search preferences"), this);
    dialog_layout->addWidget(browser, 1);
    const auto add_category = [browser](QGroupBox *group) {
      auto *page = new QScrollArea(browser);
      page->setWidgetResizable(true);
      page->setFrameShape(QFrame::NoFrame);
      auto *content = new QWidget(page);
      auto *column  = new QVBoxLayout(content);
      column->addWidget(group);
      column->addStretch();
      page->setWidget(content);
      browser->add_page(group->title(), page);
    };

    auto *import_group_box        = new QGroupBox(tr("Import"), this);
    auto *import_form             = new QFormLayout();
    keep_current_config_checkbox_ = new QCheckBox(tr("Always keep current config"), this);
    keep_current_config_checkbox_->setChecked(
        QSettings().value(kKeepCurrentConfigKey, false).toBool());
    keep_current_config_checkbox_->setToolTip(
        tr("Keep the current processing settings, including Time Window and Time Stride, when "
           "opening a new .holo file. When off, load settings saved in the file if available."));
    add_checkbox_row(import_form, keep_current_config_checkbox_, tr("Always keep current config"));
    import_group_box->setLayout(import_form);
    add_category(import_group_box);

    auto *image_rendering_group_box                 = new QGroupBox(tr("Image rendering"), this);
    auto *image_rendering_form                      = new QFormLayout();
    const auto [focus_slider_min, focus_slider_max] = focus_slider_range(QSettings());
    focus_slider_min_spin_ = create_spin_box(this, 1, focus_slider_max - 1, focus_slider_min);
    focus_slider_max_spin_ = create_spin_box(this, focus_slider_min + 1,
                                             std::numeric_limits<int>::max(), focus_slider_max);
    add_control_row(image_rendering_form, focus_slider_min_spin_, tr("Focus slider's min"));
    add_control_row(image_rendering_form, focus_slider_max_spin_, tr("Focus slider's max"));
    image_rendering_group_box->setLayout(image_rendering_form);
    add_category(image_rendering_group_box);

    auto *advanced = new QGroupBox(tr("Advanced"), this);
    auto *advanced_form = new QFormLayout(advanced);
    enable_f16_checkbox_ = new QCheckBox(this);
    enable_f16_checkbox_->setChecked(options_.f16);
    enable_f16_checkbox_->setToolTip(
        tr("Allow half precision for compatible PCA, Fresnel, spatial filter and phase correction "
           "operations. Turn off to use F32. Applying this change rebuilds the pipeline."));
    add_checkbox_row(advanced_form, enable_f16_checkbox_, tr("Allow F16 computations"));
    fusion_checkbox_ = new QCheckBox(this);
    fusion_checkbox_->setChecked(options_.fusion);
    fusion_checkbox_->setToolTip(
        tr("Combine compatible operations to avoid temporary buffers and kernel launches. "
           "Use decomposed Fresnel propagation when supported."));
    add_checkbox_row(advanced_form, fusion_checkbox_, tr("Cooperative fusion"));
    algebra_checkbox_ = new QCheckBox(this);
    algebra_checkbox_->setChecked(options_.algebra);
    algebra_checkbox_->setToolTip(
        tr("Simplify equivalent expressions before execution. With fusion enabled, "
           "the compiler can compare alternative expressions."));
    add_checkbox_row(advanced_form, algebra_checkbox_, tr("Algebraic optimization"));
    add_category(advanced);

    auto *recording_group_box = new QGroupBox(tr("Recording"), this);
    auto *recording_form      = new QFormLayout();
    auto_processed_record_count_checkbox_ =
        new QCheckBox(tr("Set processed frame count from import range and Time Stride"), this);
    auto_processed_record_count_checkbox_->setChecked(
        QSettings().value(kAutoProcessedRecordCountKey, true).toBool());
    auto_processed_record_count_checkbox_->setToolTip(
        tr("For processed recording from a .holo file, set Nb. of frames to "
           "(End index - Start index) / Time Stride."));
    add_checkbox_row(recording_form, auto_processed_record_count_checkbox_,
                     tr("Set processed frame count automatically"));
    recording_group_box->setLayout(recording_form);
    add_category(recording_group_box);

    auto *layout_group_box         = new QGroupBox(tr("Layout"), this);
    auto *layout_form              = new QFormLayout();
    save_controls_layout_checkbox_ = new QCheckBox(tr("Save controls layout on exit"), this);
    save_controls_layout_checkbox_->setChecked(
        QSettings().value(kSaveControlsLayoutKey, false).toBool());
    save_controls_layout_checkbox_->setToolTip(
        tr("Restore collapsed sections and pane widths the next time Holoflow starts."));
    add_checkbox_row(layout_form, save_controls_layout_checkbox_,
                     tr("Save controls layout on exit"));
    layout_group_box->setLayout(layout_form);
    add_category(layout_group_box);

    auto *appearance_group = new QGroupBox(tr("Appearance"), this);
    auto *appearance_form  = new QFormLayout();
    theme_combo_           = new QComboBox(this);
    theme_combo_->setToolTip(tr("Choose the appearance used throughout Holovibes."));
    delete_theme_button_ = new QPushButton(tr("Delete theme…"), this);
    delete_theme_button_->setToolTip(tr("Delete the selected custom theme file."));
    refresh_theme_choices(saved_theme_id(QSettings{}));
    add_control_row(appearance_form, theme_combo_, tr("Theme"));
    add_control_row(appearance_form, delete_theme_button_, tr("Custom theme file"));
    connect(delete_theme_button_, &QPushButton::clicked, this, [this]() {
      const QString id = theme_combo_->currentData().toString();
      if (!custom_theme_ids().contains(id))
        return;
      if (QMessageBox::question(this, tr("Delete theme"),
                                tr("Delete the custom theme “%1”?").arg(custom_theme_name(id))) !=
          QMessageBox::Yes)
        return;
      QSettings  settings;
      const bool was_active = saved_theme_id(settings) == id;
      QString    error;
      if (!delete_custom_theme(settings, id, &error)) {
        QMessageBox::warning(this, tr("Cannot delete theme"), error);
        return;
      }
      if (was_active) {
        settings.sync();
        apply_saved_theme(*qApp, settings);
      }
      refresh_theme_choices(saved_theme_id(settings));
    });
    auto *customize_theme_button = new QPushButton(tr("Customize…"), this);
    customize_theme_button->setToolTip(
        tr("Edit all colors, save named themes, or import and export JSON."));
    add_control_row(appearance_form, customize_theme_button, tr("Custom themes"));
    connect(customize_theme_button, &QPushButton::clicked, this, [this]() {
      QSettings         settings;
      ThemeEditorDialog editor(this, settings, theme_combo_->currentData().toString());
      if (editor.exec() != QDialog::Accepted)
        return;
      refresh_theme_choices(editor.selected_id());
      apply_button_->setEnabled(true);
    });
    appearance_group->setLayout(appearance_form);
    add_category(appearance_group);

    // Dump preferences
    auto *graph_spec_dump_group_box =
        setup_graph_spec_dump_preferences(manager_.get_graph_spec_dump_preferences());
    add_category(graph_spec_dump_group_box);

    auto *graph_compiled_dump_group_box =
        setup_graph_compiled_dump_preferences(manager_.get_graph_compiled_dump_preferences());
    add_category(graph_compiled_dump_group_box);

    auto *runtime_failure_group_box = new QGroupBox(tr("Failure Diagnostics"), this);
    auto *runtime_failure_form      = new QFormLayout();
    runtime_failure_graph_checkbox_ = new QCheckBox(this);
    runtime_failure_graph_checkbox_->setChecked(manager_.dump_runtime_failure_graphs());
    runtime_failure_graph_checkbox_->setToolTip(
        tr("Save graph_build_failure.dot when a task rejects an input while the pipeline is being "
           "built, compilation_failure.dot for compiler errors, and runtime_failure.dot for "
           "runtime errors and Windows exceptions."));
    add_checkbox_row(runtime_failure_form, runtime_failure_graph_checkbox_,
                     tr("Dump graph on failure"));
    runtime_failure_group_box->setLayout(runtime_failure_form);
    add_category(runtime_failure_group_box);
    // Apply / Close
    auto *button_box = new QDialogButtonBox(QDialogButtonBox::Close, this);
    apply_button_    = button_box->addButton(tr("Apply"), QDialogButtonBox::ActionRole);
    apply_button_->setDisabled(true);
    dialog_layout->addWidget(button_box);

    connect(apply_button_, &QPushButton::clicked, this, [this]() { update_preferences(); });
    connect(button_box, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect_signals();
  }

private:
  void refresh_theme_choices(const QString &preferred_id) {
    const QSignalBlocker blocker(theme_combo_);
    theme_combo_->clear();
    theme_combo_->addItem(tr("Light"), QStringLiteral("light"));
    theme_combo_->addItem(tr("Dark"), QStringLiteral("dark"));
    for (const QString &id : custom_theme_ids())
      theme_combo_->addItem(custom_theme_name(id), id);
    const int index = theme_combo_->findData(preferred_id);
    theme_combo_->setCurrentIndex(index >= 0 ? index : 0);
    delete_theme_button_->setEnabled(
        theme_combo_->currentData().toString().startsWith(QLatin1String("custom_")));
  }

  QGroupBox *
  setup_graph_spec_dump_preferences(const GraphSpecDumpPreferences &graph_spec_dump_preferences) {
    auto *group_box  = new QGroupBox(tr("Graph Dump Spec"), this);
    auto *input_form = new QFormLayout();
    input_form->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    graph_spec_dump_preferences_widgets_.rankdir_combo_ =
        create_combo_box(this, QStringList{"LR", "TB"});
    if (graph_spec_dump_preferences.rankdir == GraphSpecDumpPreferences::Rankdir::TopToBottom) {
      graph_spec_dump_preferences_widgets_.rankdir_combo_->setCurrentText("TB");
    }

    add_control_row(input_form, graph_spec_dump_preferences_widgets_.rankdir_combo_,
                    tr("Graph rankdir"));

    graph_spec_dump_preferences_widgets_.floating_point_precision_spin_ =
        create_spin_box(this, 0, 17, graph_spec_dump_preferences.floating_point_precision);
    graph_spec_dump_preferences_widgets_.floating_point_precision_spin_->setToolTip(
        tr("Number of digits after the decimal point in scientific notation."));
    add_control_row(input_form, graph_spec_dump_preferences_widgets_.floating_point_precision_spin_,
                    tr("Floating-point precision"));

    graph_spec_dump_preferences_widgets_.node_name_checkbox_ = new QCheckBox(this);
    graph_spec_dump_preferences_widgets_.node_name_checkbox_->setChecked(
        graph_spec_dump_preferences.dump_node_name);
    graph_spec_dump_preferences_widgets_.node_name_checkbox_->setToolTip(
        tr("Include node names in the graph dump."));
    add_checkbox_row(input_form, graph_spec_dump_preferences_widgets_.node_name_checkbox_,
                     tr("Node names"));

    graph_spec_dump_preferences_widgets_.node_kind_checkbox_ = new QCheckBox(this);
    graph_spec_dump_preferences_widgets_.node_kind_checkbox_->setChecked(
        graph_spec_dump_preferences.dump_node_kind);
    graph_spec_dump_preferences_widgets_.node_kind_checkbox_->setToolTip(
        tr("Include node kinds in the graph dump."));
    add_checkbox_row(input_form, graph_spec_dump_preferences_widgets_.node_kind_checkbox_,
                     tr("Node kinds"));

    graph_spec_dump_preferences_widgets_.node_settings_checkbox_ = new QCheckBox(this);
    graph_spec_dump_preferences_widgets_.node_settings_checkbox_->setChecked(
        graph_spec_dump_preferences.dump_node_settings);
    graph_spec_dump_preferences_widgets_.node_settings_checkbox_->setToolTip(
        tr("Include node settings in the graph dump."));
    add_checkbox_row(input_form, graph_spec_dump_preferences_widgets_.node_settings_checkbox_,
                     tr("Node settings"));

    graph_spec_dump_preferences_widgets_.edge_indices_checkbox_ = new QCheckBox(this);
    graph_spec_dump_preferences_widgets_.edge_indices_checkbox_->setChecked(
        graph_spec_dump_preferences.dump_edge_indices);
    graph_spec_dump_preferences_widgets_.edge_indices_checkbox_->setToolTip(
        tr("Include edge indices in the graph dump."));
    add_checkbox_row(input_form, graph_spec_dump_preferences_widgets_.edge_indices_checkbox_,
                     tr("Edge indices"));

    group_box->setLayout(input_form);
    return group_box;
  }

  // TODO add compiled graph preferences args
  QGroupBox *setup_graph_compiled_dump_preferences(
      const GraphCompiledDumpPreferences &graph_compiled_dump_preferences) {
    auto *group_box  = new QGroupBox(tr("Graph Compiled Spec"), this);
    auto *input_form = new QFormLayout();
    input_form->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    graph_compiled_dump_preferences_widgets_.rankdir_combo_ =
        create_combo_box(this, QStringList{"LR", "TB"});
    if (graph_compiled_dump_preferences.rankdir ==
        GraphCompiledDumpPreferences::Rankdir::TopToBottom) {
      graph_compiled_dump_preferences_widgets_.rankdir_combo_->setCurrentText("TB");
    }

    graph_compiled_dump_preferences_widgets_.rankdir_combo_->setToolTip(
        tr("Direction used by the normal compiled-graph layout."));
    add_control_row(input_form, graph_compiled_dump_preferences_widgets_.rankdir_combo_,
                    tr("Rank direction"));

    graph_compiled_dump_preferences_widgets_.layout_combo_ =
        create_combo_box(this, QStringList{tr("Normal"), tr("Stairs"), tr("Block"), tr("Snake")});
    graph_compiled_dump_preferences_widgets_.layout_combo_->setCurrentIndex(
        static_cast<int>(graph_compiled_dump_preferences.layout));
    graph_compiled_dump_preferences_widgets_.layout_combo_->setToolTip(
        tr("Arrange sections normally, as horizontal stairs, as a left-aligned block, or in "
           "alternating snake rows."));
    graph_compiled_dump_preferences_widgets_.rankdir_combo_->setEnabled(
        graph_compiled_dump_preferences.layout == GraphCompiledDumpPreferences::Layout::Normal);
    add_control_row(input_form, graph_compiled_dump_preferences_widgets_.layout_combo_,
                    tr("Section layout"));

    graph_compiled_dump_preferences_widgets_.floating_point_precision_spin_ =
        create_spin_box(this, 0, 17, graph_compiled_dump_preferences.floating_point_precision);
    graph_compiled_dump_preferences_widgets_.floating_point_precision_spin_->setToolTip(
        tr("Number of digits after the decimal point in scientific notation."));
    add_control_row(input_form,
                    graph_compiled_dump_preferences_widgets_.floating_point_precision_spin_,
                    tr("Floating-point precision"));

    graph_compiled_dump_preferences_widgets_.node_name_checkbox_ = new QCheckBox(this);
    graph_compiled_dump_preferences_widgets_.node_name_checkbox_->setChecked(
        graph_compiled_dump_preferences.dump_node_name);
    graph_compiled_dump_preferences_widgets_.node_name_checkbox_->setToolTip(
        tr("Include node names in the compiled graph."));
    add_checkbox_row(input_form, graph_compiled_dump_preferences_widgets_.node_name_checkbox_,
                     tr("Node names"));

    graph_compiled_dump_preferences_widgets_.node_kind_checkbox_ = new QCheckBox(this);
    graph_compiled_dump_preferences_widgets_.node_kind_checkbox_->setChecked(
        graph_compiled_dump_preferences.dump_node_kind);
    graph_compiled_dump_preferences_widgets_.node_kind_checkbox_->setToolTip(
        tr("Include node kinds in the compiled graph."));
    add_checkbox_row(input_form, graph_compiled_dump_preferences_widgets_.node_kind_checkbox_,
                     tr("Node kinds"));

    graph_compiled_dump_preferences_widgets_.node_settings_checkbox_ = new QCheckBox(this);
    graph_compiled_dump_preferences_widgets_.node_settings_checkbox_->setChecked(
        graph_compiled_dump_preferences.dump_node_settings);
    graph_compiled_dump_preferences_widgets_.node_settings_checkbox_->setToolTip(
        tr("Include node settings in the compiled graph."));
    add_checkbox_row(input_form, graph_compiled_dump_preferences_widgets_.node_settings_checkbox_,
                     tr("Node settings"));

    graph_compiled_dump_preferences_widgets_.node_in_out_tids_ = new QCheckBox(this);
    graph_compiled_dump_preferences_widgets_.node_in_out_tids_->setChecked(
        graph_compiled_dump_preferences.dump_node_in_out_tids);
    graph_compiled_dump_preferences_widgets_.node_in_out_tids_->setToolTip(
        tr("Include node input and output TIDs in the compiled graph."));
    add_checkbox_row(input_form, graph_compiled_dump_preferences_widgets_.node_in_out_tids_,
                     tr("Node I/O TIDs"));

    graph_compiled_dump_preferences_widgets_.edge_indices_checkbox_ = new QCheckBox(this);
    graph_compiled_dump_preferences_widgets_.edge_indices_checkbox_->setChecked(
        graph_compiled_dump_preferences.dump_edge_indices);
    graph_compiled_dump_preferences_widgets_.edge_indices_checkbox_->setToolTip(
        tr("Include edge indices in the compiled graph."));
    add_checkbox_row(input_form, graph_compiled_dump_preferences_widgets_.edge_indices_checkbox_,
                     tr("Edge indices"));

    graph_compiled_dump_preferences_widgets_.edge_desc_checkbox_ = new QCheckBox(this);
    graph_compiled_dump_preferences_widgets_.edge_desc_checkbox_->setChecked(
        graph_compiled_dump_preferences.dump_edge_descriptions);
    graph_compiled_dump_preferences_widgets_.edge_desc_checkbox_->setToolTip(
        tr("Include edge descriptions in the compiled graph."));
    add_checkbox_row(input_form, graph_compiled_dump_preferences_widgets_.edge_desc_checkbox_,
                     tr("Edge descriptions"));

    graph_compiled_dump_preferences_widgets_.section_toggle_checkbox_ = new QCheckBox(this);
    graph_compiled_dump_preferences_widgets_.section_toggle_checkbox_->setChecked(
        graph_compiled_dump_preferences.dump_section_info);
    graph_compiled_dump_preferences_widgets_.section_toggle_checkbox_->setToolTip(
        tr("Include section information in the compiled graph."));
    add_checkbox_row(input_form, graph_compiled_dump_preferences_widgets_.section_toggle_checkbox_,
                     tr("Section info"));

    graph_compiled_dump_preferences_widgets_.section_stream_addr_checkbox_ = new QCheckBox(this);
    graph_compiled_dump_preferences_widgets_.section_stream_addr_checkbox_->setChecked(
        graph_compiled_dump_preferences.dump_section_stream_addr);
    graph_compiled_dump_preferences_widgets_.section_stream_addr_checkbox_->setToolTip(
        tr("Include section stream addresses in the compiled graph."));
    add_checkbox_row(input_form,
                     graph_compiled_dump_preferences_widgets_.section_stream_addr_checkbox_,
                     tr("Section stream addresses"));

    graph_compiled_dump_preferences_widgets_.resources_toggle_checkbox_ = new QCheckBox(this);
    graph_compiled_dump_preferences_widgets_.resources_toggle_checkbox_->setChecked(
        graph_compiled_dump_preferences.dump_resource_info);
    graph_compiled_dump_preferences_widgets_.resources_toggle_checkbox_->setToolTip(
        tr("Include resource information in the compiled graph."));
    add_checkbox_row(input_form,
                     graph_compiled_dump_preferences_widgets_.resources_toggle_checkbox_,
                     tr("Resource info"));

    group_box->setLayout(input_form);
    return group_box;
  }

  void update_preferences() {
    // const auto &specs_ = nullptr;
    // holoflow::core::to_dot(specs_);
    apply_button_->setEnabled(false);
    auto graph_spec_dump_preferences = GraphSpecDumpPreferences{
        .rankdir = graph_spec_dump_preferences_widgets_.rankdir_combo_->currentText() == "LR"
                       ? GraphSpecDumpPreferences::Rankdir::LeftToRight
                       : GraphSpecDumpPreferences::Rankdir::TopToBottom,

        .floating_point_precision =
            graph_spec_dump_preferences_widgets_.floating_point_precision_spin_->value(),

        .dump_node_name = graph_spec_dump_preferences_widgets_.node_name_checkbox_->isChecked(),
        .dump_node_kind = graph_spec_dump_preferences_widgets_.node_kind_checkbox_->isChecked(),
        .dump_node_settings =
            graph_spec_dump_preferences_widgets_.node_settings_checkbox_->isChecked(),
        .dump_edge_indices =
            graph_spec_dump_preferences_widgets_.edge_indices_checkbox_->isChecked()};

    auto graph_compiled_dump_preferences = GraphCompiledDumpPreferences{
        .rankdir = graph_compiled_dump_preferences_widgets_.rankdir_combo_->currentText() == "LR"
                       ? GraphCompiledDumpPreferences::Rankdir::LeftToRight
                       : GraphCompiledDumpPreferences::Rankdir::TopToBottom,
        .layout  = static_cast<GraphCompiledDumpPreferences::Layout>(
            graph_compiled_dump_preferences_widgets_.layout_combo_->currentIndex()),

        .floating_point_precision =
            graph_compiled_dump_preferences_widgets_.floating_point_precision_spin_->value(),

        .dump_node_name = graph_compiled_dump_preferences_widgets_.node_name_checkbox_->isChecked(),
        .dump_node_kind = graph_compiled_dump_preferences_widgets_.node_kind_checkbox_->isChecked(),
        .dump_node_settings =
            graph_compiled_dump_preferences_widgets_.node_settings_checkbox_->isChecked(),
        .dump_node_in_out_tids =
            graph_compiled_dump_preferences_widgets_.node_in_out_tids_->isChecked(),
        .dump_edge_indices =
            graph_compiled_dump_preferences_widgets_.edge_indices_checkbox_->isChecked(),
        .dump_edge_descriptions =
            graph_compiled_dump_preferences_widgets_.edge_desc_checkbox_->isChecked(),
        .dump_section_info =
            graph_compiled_dump_preferences_widgets_.section_toggle_checkbox_->isChecked(),
        .dump_section_stream_addr =
            graph_compiled_dump_preferences_widgets_.section_stream_addr_checkbox_->isChecked(),
        .dump_resource_info =
            graph_compiled_dump_preferences_widgets_.resources_toggle_checkbox_->isChecked()};

    manager_.update_graph_spec_dump_preferences(graph_spec_dump_preferences);
    manager_.update_graph_compiled_dump_preferences(graph_compiled_dump_preferences);
    manager_.set_dump_runtime_failure_graphs(runtime_failure_graph_checkbox_->isChecked());
    QSettings  settings;
    const bool auto_count_changed = settings.value(kAutoProcessedRecordCountKey, true).toBool() !=
                                    auto_processed_record_count_checkbox_->isChecked();
    const auto previous = options_;
    options_.f16        = enable_f16_checkbox_->isChecked();
    options_.fusion     = fusion_checkbox_->isChecked();
    options_.algebra    = algebra_checkbox_->isChecked();
    if (previous != options_) {
      settings.beginGroup("preferences");
      options_.save(settings);
      settings.endGroup();
    }
    settings.setValue(kKeepCurrentConfigKey, keep_current_config_checkbox_->isChecked());
    settings.setValue(kAutoProcessedRecordCountKey,
                      auto_processed_record_count_checkbox_->isChecked());
    settings.setValue(kSaveControlsLayoutKey, save_controls_layout_checkbox_->isChecked());
    const auto [old_focus_slider_min, old_focus_slider_max] = focus_slider_range(settings);
    const int focus_slider_min                              = focus_slider_min_spin_->value();
    const int focus_slider_max                              = focus_slider_max_spin_->value();
    settings.setValue(kFocusSliderMinKey, focus_slider_min);
    settings.setValue(kFocusSliderMaxKey, focus_slider_max);
    const QString theme_id = theme_combo_->currentData().toString();
    save_theme_id(settings, theme_id);
    save_graph_preferences(settings, graph_spec_dump_preferences, graph_compiled_dump_preferences);
    settings.sync();
    apply_saved_theme(*qApp, settings);
    if (auto_count_changed || previous != options_)
      on_processing_changed_(auto_count_changed);
    if (old_focus_slider_min != focus_slider_min || old_focus_slider_max != focus_slider_max)
      on_focus_slider_range_changed_(focus_slider_min, focus_slider_max);
  }

  void connect_signals() {
    connect(graph_spec_dump_preferences_widgets_.rankdir_combo_,
            qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this](int) { apply_button_->setEnabled(true); });
    connect(graph_spec_dump_preferences_widgets_.floating_point_precision_spin_,
            qOverload<int>(&QSpinBox::valueChanged), this,
            [this](int) { apply_button_->setEnabled(true); });
    connect(graph_spec_dump_preferences_widgets_.node_name_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_spec_dump_preferences_widgets_.node_kind_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_spec_dump_preferences_widgets_.node_settings_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_spec_dump_preferences_widgets_.edge_indices_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });

    connect(graph_compiled_dump_preferences_widgets_.rankdir_combo_,
            qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this](int) { apply_button_->setEnabled(true); });
    connect(graph_compiled_dump_preferences_widgets_.layout_combo_,
            qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int index) {
              graph_compiled_dump_preferences_widgets_.rankdir_combo_->setEnabled(
                  index == static_cast<int>(GraphCompiledDumpPreferences::Layout::Normal));
              apply_button_->setEnabled(true);
            });
    connect(graph_compiled_dump_preferences_widgets_.floating_point_precision_spin_,
            qOverload<int>(&QSpinBox::valueChanged), this,
            [this](int) { apply_button_->setEnabled(true); });
    connect(graph_compiled_dump_preferences_widgets_.node_name_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_compiled_dump_preferences_widgets_.node_kind_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_compiled_dump_preferences_widgets_.node_settings_checkbox_, &QCheckBox::toggled,
            this, [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_compiled_dump_preferences_widgets_.node_in_out_tids_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_compiled_dump_preferences_widgets_.edge_indices_checkbox_, &QCheckBox::toggled,
            this, [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_compiled_dump_preferences_widgets_.edge_desc_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_compiled_dump_preferences_widgets_.section_toggle_checkbox_, &QCheckBox::toggled,
            this, [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_compiled_dump_preferences_widgets_.section_stream_addr_checkbox_,
            &QCheckBox::toggled, this, [this](bool) { apply_button_->setEnabled(true); });
    connect(graph_compiled_dump_preferences_widgets_.resources_toggle_checkbox_,
            &QCheckBox::toggled, this, [this](bool) { apply_button_->setEnabled(true); });
    connect(runtime_failure_graph_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    connect(focus_slider_min_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
            [this](int value) {
              focus_slider_max_spin_->setMinimum(value + 1);
              apply_button_->setEnabled(true);
            });
    connect(focus_slider_max_spin_, qOverload<int>(&QSpinBox::valueChanged), this,
            [this](int value) {
              focus_slider_min_spin_->setMaximum(value - 1);
              apply_button_->setEnabled(true);
            });
    connect(keep_current_config_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    for (auto *option : {enable_f16_checkbox_, fusion_checkbox_, algebra_checkbox_})
      connect(option, &QCheckBox::toggled, this, [this](bool) { apply_button_->setEnabled(true); });
    connect(auto_processed_record_count_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    connect(save_controls_layout_checkbox_, &QCheckBox::toggled, this,
            [this](bool) { apply_button_->setEnabled(true); });
    connect(theme_combo_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) {
      apply_button_->setEnabled(true);
      delete_theme_button_->setEnabled(
          theme_combo_->currentData().toString().startsWith(QLatin1String("custom_")));
    });
  }

  holovibes::pipeline::Manager &manager_;
  ArrayProcessingOptions       &options_;
  std::function<void(bool)>     on_processing_changed_;
  std::function<void(int, int)> on_focus_slider_range_changed_;

  QPushButton *apply_button_ = nullptr;

  struct GraphSpecDumpPreferencesWidgets {
    // dump preferences
    // rankdir: LR | TB
    QComboBox *rankdir_combo_                 = nullptr;
    QSpinBox  *floating_point_precision_spin_ = nullptr;
    // Nodes
    QCheckBox *node_name_checkbox_     = nullptr;
    QCheckBox *node_kind_checkbox_     = nullptr;
    QCheckBox *node_settings_checkbox_ = nullptr;
    // Edges
    QCheckBox *edge_indices_checkbox_ = nullptr;
  };
  GraphSpecDumpPreferencesWidgets graph_spec_dump_preferences_widgets_;

  struct GraphCompiledDumpPreferencesWidgets {
    // dump preferences
    // rankdir: LR | TB
    QComboBox *rankdir_combo_                 = nullptr;
    QComboBox *layout_combo_                  = nullptr;
    QSpinBox  *floating_point_precision_spin_ = nullptr;
    QCheckBox *node_name_checkbox_            = nullptr;
    QCheckBox *node_kind_checkbox_            = nullptr;
    QCheckBox *node_settings_checkbox_        = nullptr;
    QCheckBox *node_in_out_tids_              = nullptr;
    // Edges
    QCheckBox *edge_indices_checkbox_ = nullptr;
    QCheckBox *edge_desc_checkbox_    = nullptr;

    // Section
    QCheckBox *section_toggle_checkbox_      = nullptr;
    QCheckBox *section_stream_addr_checkbox_ = nullptr;

    // Resources
    QCheckBox *resources_toggle_checkbox_ = nullptr;
  };
  GraphCompiledDumpPreferencesWidgets graph_compiled_dump_preferences_widgets_;
  QCheckBox                          *runtime_failure_graph_checkbox_       = nullptr;
  QCheckBox                          *keep_current_config_checkbox_         = nullptr;
  QCheckBox                          *enable_f16_checkbox_                  = nullptr;
  QCheckBox                          *fusion_checkbox_                      = nullptr;
  QCheckBox                          *algebra_checkbox_                     = nullptr;
  QCheckBox                          *auto_processed_record_count_checkbox_ = nullptr;
  QCheckBox                          *save_controls_layout_checkbox_        = nullptr;
  QSpinBox                           *focus_slider_min_spin_                = nullptr;
  QSpinBox                           *focus_slider_max_spin_                = nullptr;
  QComboBox                          *theme_combo_                          = nullptr;
  QPushButton                        *delete_theme_button_                  = nullptr;
};

} // namespace

void show_preferences_dialog(QWidget *parent, pipeline::Manager &manager,
                             ArrayProcessingOptions       &options,
                             std::function<void(bool)>     on_processing_changed,
                             std::function<void(int, int)> on_focus_slider_range_changed) {
  PreferencesDialog dialog(parent, manager, options, std::move(on_processing_changed),
                           std::move(on_focus_slider_range_changed));
  dialog.exec();
}

} // namespace holovibes::ui
